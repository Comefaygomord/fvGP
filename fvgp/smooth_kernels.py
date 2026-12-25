"""Kernels for smooth functions and for many inputs, by name: ``GP(x, y, kernel_function="additive")``.

The default kernel of :py:class:`fvgp.GP`, Matern-3/2, expects functions with one derivative. On smoother functions
it needs more data for the same error. This module has

- ``"matern52"`` and ``"rbf"``: the same kernel with two derivatives, and with all of them. One length scale per
  input, like the default.
- ``"additive"``: a Matern-5/2 kernel of all inputs plus one Gaussian kernel per input,

      k(x, x') = s k_5/2(x, x') + a / D sum_i exp(-(x_i - x'_i)^2 / (2 q_i^2)).

  A draw from it is f(x) = g(x) + sum_i f_i(x_i). A kernel of all inputs learns only near the data, and in 20
  dimensions nothing is near. A function f_i of one input is learned from all the points, wherever their other
  coordinates are. Many real functions are mostly such a sum; g takes the rest. The marginal likelihood
  decides between the two through s and a.

Measurements are in dev/smooth_functions.md.

Every kernel here is an object that is called like a kernel function, ``k(x1, x2, hyperparameters)``, and brings its
own start values, bounds and gradient. It ignores hyperparameters beyond its own, so they can belong to the noise.
"""
import numpy as np
from scipy.linalg import blas, eigh

from .gp_lin_alg import dense_product
from .kernels import _map_row_blocks, _points, _scaled_distances


def _ranges(x):
    ranges = np.ptp(x, axis=0)
    return np.where(ranges > 0., ranges, 1.)


def _variance(y): return float(np.var(y)) or 1.


def _lower_to_full(A):
    """Copies the lower triangle of a column-major matrix to the upper one, in place."""
    n, step = len(A), 256
    for a in range(0, n, step):
        block = A[a:a + step, a:a + step]
        i, j = np.triu_indices(len(block), 1)
        block[i, j] = block[j, i]
        A[a:a + step, a + step:] = A[a + step:, a:a + step].T
    return A


def _squared_distances(z):
    """|z_i - z_j|^2 of all pairs from one matrix product. The rounding error, 1e-16 |z|^2, is harmless because the
    kernels here are smooth functions of the squared distance."""
    z = z - z.mean(0)
    A = blas.dsyrk(-2., z.T, trans=1, lower=1)
    norm = -.5 * A.diagonal()

    def work(a, b):         # rows of the transpose, which are the columns of A
        A.T[a:b] += norm[a:b, None] + norm
        np.maximum(A.T[a:b], 0., out=A.T[a:b])
    _map_row_blocks(work, *A.shape)
    _lower_to_full(A)
    A[np.diag_indices(len(A))] = 0.
    return A


class _GaussianOfOneInput:
    """exp(-(x_i - x_j)^2 / (2 q^2)) for the values x of one input, as T C T^T.

    T holds the Chebyshev polynomials of degree 0 ... r - 1 at the points, which do not depend on q, and C the
    coefficients of the kernel in them. The kernel is an entire function, so the error falls faster than
    exponentially in r: with the r used here it is below 1e-12 (see the test). So a sum of such kernels, and its
    derivatives, cost a product of matrices with a few dozen columns per input instead of N^2 exponentials.
    """

    def __init__(self, x, q):
        low, high = x.min(), x.max()
        half = .5 * (high - low) or 1.
        self.ratio = ratio = half / q
        self.q = q
        r = self.r = int(np.ceil(16 + 7.5 * ratio))
        T = np.empty((len(x), r), order="F")
        u = (x - .5 * (low + high)) / half
        T[:, 0], T[:, 1] = 1., u
        for k in range(2, r): T[:, k] = 2. * u * T[:, k - 1] - T[:, k - 2]
        self.T = T
        angle = np.pi * (np.arange(r) + .5) / r
        nodes = np.cos(angle)
        self.square = (ratio * np.subtract.outer(nodes, nodes)) ** 2     # (x - x')^2 / q^2 at the nodes
        self.at_nodes = np.exp(-.5 * self.square)
        self.transform = 2. / r * np.cos(np.outer(np.arange(r), angle))  # values at the nodes -> coefficients
        self.transform[0] *= .5

    # Every product here is by scipy's BLAS (dense_product, eigh), however small: numpy's threads would compete with
    # scipy's for the cores, which made training on 200 points 7 times slower on 4 cores.
    def _in_polynomials(self, at_nodes):
        return dense_product(dense_product(self.transform, at_nodes), self.transform.T)

    def coefficients(self): return self._in_polynomials(self.at_nodes)

    def coefficients_dq(self): return self._in_polynomials(self.at_nodes * self.square / self.q)

    def factor(self):
        """B with B B^T = T C T^T, without the directions that add nothing."""
        C = self.coefficients()
        values, vectors = eigh(.5 * (C + C.T))
        keep = values > 1e-15 * values[-1]
        return dense_product(self.T, vectors[:, keep] * np.sqrt(values[keep]))


class StationaryKernel:
    """A kernel of the scaled distance: ``nu`` = 2.5 for Matern-5/2, ``np.inf`` for the Gaussian (RBF) kernel.

    Hyperparameters: ``[signal variance, one length scale per input]``.
    """

    def __init__(self, nu=2.5):
        if nu not in (2.5, np.inf): raise ValueError("nu must be 2.5 or np.inf; 1.5 is the default kernel of GP")
        self.nu = nu

    def n_hyperparameters(self, input_dim): return input_dim + 1

    def _check(self, hyperparameters, x):
        n = self.n_hyperparameters(x.shape[1])
        if len(hyperparameters) < n:
            raise ValueError(f"{type(self).__name__} needs {n} hyperparameters for {x.shape[1]} inputs, "
                             f"got {len(hyperparameters)}")
        return np.asarray(hyperparameters, dtype=float)

    def _unit(self, square, derivative=False):
        """k for a signal variance of 1 from the *squared* distances d^2, and with ``derivative`` also
        w = -k'(d) / d, from which dk/dl_i = w (x_i - x'_i)^2 / l_i^3 without a division by the distance."""
        if self.nu == np.inf:
            k = np.exp(-.5 * square)
            return (k, k) if derivative else k
        d = np.sqrt(5. * square)
        e = np.exp(-d)
        k = (1. + d + 5. / 3. * square) * e
        return (k, 5. / 3. * (1. + d) * e) if derivative else k

    def __call__(self, x1, x2, hyperparameters):
        same = x1 is x2
        x1, x2, _ = _points(x1, x2)
        h = self._check(hyperparameters, x1)
        return self._symmetric(x1, h) if same else self._rectangular(x1, x2, h)

    def _symmetric(self, x, h):
        """k(x, x), column-major."""
        K = _squared_distances(x / h[1:x.shape[1] + 1])

        def work(a, b): K.T[a:b] = h[0] * self._unit(K.T[a:b])
        _map_row_blocks(work, *K.shape)
        return K

    def _rectangular(self, x1, x2, h):
        out = np.empty((len(x1), len(x2)))

        def work(a, b): out[a:b] = self._rows(x1[a:b], x2, h)
        _map_row_blocks(work, *out.shape)
        return out

    def _rows(self, x1, x2, h):
        return h[0] * self._unit(_scaled_distances(x1, x2, h[1:x1.shape[1] + 1]) ** 2)

    def contraction(self, x, hyperparameters, G):
        """``sum_ij G_ij dk(x_i, x_j)/dh`` for every hyperparameter and a symmetric ``G``, without storing a
        derivative of the matrix. Hyperparameters that are not the kernel's get 0.

        For the length scales it is sum_ij W_ij (z_i - z_j)^2 = 2 sum_i z_i^2 sum_j W_ij - 2 z^T W z with the scaled
        inputs z, one matrix product for all of them."""
        x, _, _ = _points(x, x)
        h = self._check(hyperparameters, x)
        out, D = np.zeros(len(h)), x.shape[1]
        z = (x - x.mean(0)) / h[1:D + 1]
        W = _squared_distances(z).T

        def work(a, b):
            k, w = self._unit(W[a:b], derivative=True)
            W[a:b] = w * G[a:b]
            return np.einsum('ij,ij->', k, G[a:b])
        out[0] = sum(_map_row_blocks(work, *W.shape))
        Wz = dense_product(W, np.column_stack([z, np.ones(len(z))]))
        out[1:D + 1] = 2. * h[0] / h[1:D + 1] * (np.einsum('ij,i->j', z * z, Wz[:, D]) -
                                                np.einsum('ij,ij->j', z, Wz[:, :D]))
        return out

    def default_hyperparameters(self, x, y):
        """Length scales that keep typical points correlated: distances grow with the square root of D."""
        return np.append(_variance(y), .5 * _ranges(x) * max(1., np.sqrt(x.shape[1]) / 2.))

    def default_bounds(self, x, y):
        r, v = _ranges(x), _variance(y)
        # smooth kernels fit a trend by a large variance and long length scales, hence the wide bounds
        return np.vstack([[1e-4 * v, 1e3 * v], np.column_stack([r / 100., 100. * r])])


class AdditiveKernel(StationaryKernel):
    """A kernel of all inputs plus one Gaussian kernel per input (see the top of this module).

    Hyperparameters, 2 D + 2: ``[s, l_1, ..., l_D, a, q_1, ..., q_D]``, that is the signal variance and the length
    scales of the kernel of all inputs, then the variance of the sum and the length scale of each of its parts.
    A long q_i makes the part of input i a constant, which is how an input without influence is turned off.
    """

    def n_hyperparameters(self, input_dim): return 2 * input_dim + 2

    @staticmethod
    def _parts(x, h):
        D = x.shape[1]
        return [_GaussianOfOneInput(x[:, i], q) for i, q in enumerate(h[D + 2:2 * D + 2])]

    def _symmetric(self, x, h):
        K, D = super()._symmetric(x, h), x.shape[1]
        B = np.asfortranarray(np.column_stack([part.factor() for part in self._parts(x, h)]))
        return _lower_to_full(blas.dsyrk(h[D + 1] / D, B, beta=1., c=K, lower=1, overwrite_c=1))

    def _rows(self, x1, x2, h):
        D = x1.shape[1]
        total = np.zeros((len(x1), len(x2)))
        for i, q in enumerate(h[D + 2:2 * D + 2]):
            d = np.subtract.outer(x1[:, i], x2[:, i])
            d *= d
            d *= -.5 / q ** 2
            total += np.exp(d, out=d)
        return super()._rows(x1, x2, h) + h[D + 1] / D * total

    def contraction(self, x, hyperparameters, G):
        out = super().contraction(x, hyperparameters, G)
        x, _, _ = _points(x, x)
        h, D = np.asarray(hyperparameters, dtype=float), x.shape[1]
        parts = self._parts(x, h)
        GT = dense_product(G, np.asfortranarray(np.column_stack([part.T for part in parts])))
        a = 0
        for i, part in enumerate(parts):
            M = dense_product(part.T.T, GT[:, a:a + part.r])
            a += part.r
            out[D + 1] += np.sum(M * part.coefficients()) / D
            out[D + 2 + i] = h[D + 1] / D * np.sum(M * part.coefficients_dq())
        return out

    def default_hyperparameters(self, x, y):
        return np.concatenate([super().default_hyperparameters(x, y), [_variance(y)], .5 * _ranges(x)])

    def default_bounds(self, x, y):
        r, v = _ranges(x), _variance(y)
        return np.vstack([super().default_bounds(x, y), [1e-4 * v, 1e3 * v], np.column_stack([r / 30., 100. * r])])


# what GP(kernel_function=name) makes of a name
NAMED = {"matern52": lambda: StationaryKernel(2.5), "rbf": lambda: StationaryKernel(np.inf),
         "additive": lambda: AdditiveKernel(2.5)}
