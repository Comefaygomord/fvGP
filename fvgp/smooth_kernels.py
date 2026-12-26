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
from functools import lru_cache

import numpy as np
from scipy.linalg import blas, lapack

from .gp_dense import ON_POINTS_BLOCK, lower_factor
from .gp_lin_alg import dense_product
from .kernels import _map_row_blocks, _points, _scaled_distances
from .weak_prior import ranges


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


@lru_cache(maxsize=256)
def _chebyshev(r):
    """The r nodes, and the matrix that turns values there into the coefficients of the first r polynomials."""
    angle = np.pi * (np.arange(r) + .5) / r
    transform = 2. / r * np.cos(np.outer(np.arange(r), angle))
    transform[0] *= .5
    return np.cos(angle), np.asfortranarray(transform)


class _Polynomials:
    """The Chebyshev polynomials at the values x of one input, as many as were asked for so far."""

    def __init__(self, x):
        low, high = x.min(), x.max()
        self.half = .5 * (high - low) or 1.
        self.u = (x - .5 * (low + high)) / self.half
        self.T = np.empty((len(x), 0), order="F")

    def up_to(self, r):
        """Those of degree 0 ... r - 1 in columns."""
        done = self.T.shape[1]
        if done < r:
            T = np.empty((len(self.u), r), order="F")
            T[:, :done] = self.T
            for k in range(done, r):
                if k < 2: T[:, k] = self.u if k else 1.
                else:
                    np.multiply(self.u, T[:, k - 1], out=T[:, k])
                    T[:, k] *= 2.
                    T[:, k] -= T[:, k - 2]
            self.T = T
        return self.T[:, :r]


class _GaussianOfOneInput:
    """exp(-(x_i - x_j)^2 / (2 q^2)) for the values x of one input, as T C T^T.

    T holds the Chebyshev polynomials of degree 0 ... r - 1 at the points, which do not depend on q, and C the
    coefficients of the kernel in them. The kernel is an entire function, so the error falls faster than
    exponentially in r: with the r used here it is below 1e-12 (see the test). So a sum of such kernels, and its
    derivatives, cost a product of matrices with a few dozen columns per input instead of N^2 exponentials.
    """

    def __init__(self, x, q):
        """``x``: the values, or their _Polynomials, which many q can share."""
        polynomials = x if isinstance(x, _Polynomials) else _Polynomials(x)
        self.ratio = ratio = polynomials.half / q
        self.q = q
        r = self.r = int(np.ceil(16 + 7.5 * ratio))
        self.T = polynomials.up_to(r)
        nodes, self.transform = _chebyshev(r)
        self.square = (ratio * np.subtract.outer(nodes, nodes)) ** 2     # (x - x')^2 / q^2 at the nodes
        self.at_nodes = np.asfortranarray(np.exp(-.5 * self.square))

    # Every product here is by scipy's BLAS (dense_product, pstrf), however small: numpy's threads would compete with
    # scipy's for the cores, which made training on 200 points 7 times slower on 4 cores.
    def factor(self):
        """B with B B^T = T C T^T, without the directions that add nothing: from the Cholesky factorization with
        pivoting of the kernel at the nodes, which stops where the rest is round-off."""
        L, pivots, rank, _ = lapack.dpstrf(self.at_nodes, tol=1e-15 * self.r, lower=1)
        L = np.tril(L)[:, :rank]
        permuted = np.empty_like(L)
        permuted[pivots - 1] = L
        return dense_product(self.T, dense_product(self.transform, permuted))

    def contraction(self, M):
        """sum_ij G_ij k(x_i, x_j) and its derivative with respect to q, for M = T^T G T."""
        M = dense_product(dense_product(self.transform.T, M), self.transform) * self.at_nodes
        return np.sum(M), np.sum(M * self.square) / self.q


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
        out[0] = sum(_map_row_blocks(work, *W.shape, block=ON_POINTS_BLOCK))
        Wz = dense_product(W, np.column_stack([z, np.ones(len(z))]))
        out[1:D + 1] = 2. * h[0] / h[1:D + 1] * (np.einsum('ij,i->j', z * z, Wz[:, D]) -
                                                np.einsum('ij,ij->j', z, Wz[:, :D]))
        return out

    def on_points(self, x):
        """The kernel on fixed points, for training: see :py:class:`_OnPoints`."""
        return _OnPoints(self, x)

    def default_hyperparameters(self, x, y):
        """Length scales that keep typical points correlated: distances grow with the square root of D."""
        return np.append(_variance(y), .5 * ranges(x) * max(1., np.sqrt(x.shape[1]) / 2.))

    def typical_length_scales(self, x):
        """One value per hyperparameter, nan for those that are no length scales (:py:mod:`fvgp.weak_prior`)."""
        return np.append(np.nan, np.sqrt(x.shape[1]) * ranges(x))

    def default_bounds(self, x, y):
        r, v = ranges(x), _variance(y)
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
            value, slope = part.contraction(M)
            out[D + 1] += value / D
            out[D + 2 + i] = h[D + 1] / D * slope
        return out

    def default_hyperparameters(self, x, y):
        return np.concatenate([super().default_hyperparameters(x, y), [_variance(y)], .5 * ranges(x)])

    def typical_length_scales(self, x):
        return np.concatenate([super().typical_length_scales(x), [np.nan], .5 * ranges(x)])

    def default_bounds(self, x, y):
        r, v = ranges(x), _variance(y)
        return np.vstack([super().default_bounds(x, y), [1e-4 * v, 1e3 * v], np.column_stack([r / 30., 100. * r])])


class _OnPoints:
    """A kernel of this module on the points it is trained on, at one set of hyperparameters after the other.

    It does what ``kernel(x, x, h)`` and ``kernel.contraction(x, h, G)`` do, for less: one evaluation of the exponential serves
    the matrix and its gradient, only one triangle of the symmetric matrices is touched, and their memory is used
    again. Below, matrices are column-major with a valid lower triangle, and their transposes, whose rows are
    the columns, have a valid upper one.
    """

    def __init__(self, kernel, x):
        x = np.asarray(x, dtype=float)
        self.kernel, self.hyperparameters, (n, D) = kernel, None, x.shape
        self.x = x - x.mean(0)
        self.KV, self.K, self.W = (np.zeros((n, n), order="F") for _ in range(3))
        self.additive = isinstance(kernel, AdditiveKernel)
        self.polynomials = [_Polynomials(column) for column in x.T] if self.additive else []

    def factor(self, hyperparameters, V):
        """Lower Cholesky factor of K + diag(V), in memory that the next call uses again."""
        self.hyperparameters = None
        h, D = self.kernel._check(hyperparameters, self.x), self.x.shape[1]
        KV, unit = self.KV, self.kernel._unit
        blas.dsyrk(-2., np.asfortranarray(self.x / h[1:D + 1]), beta=0., c=KV, lower=1, overwrite_c=1)
        norm = -.5 * KV.diagonal()

        def work(a, b):
            square = KV.T[a:b, a:]
            square += norm[a:b, None]
            square += norm[a:]
            np.maximum(square, 0., out=square)
            square[np.arange(b - a), np.arange(b - a)] = 0.
            k, self.W.T[a:b, a:] = unit(square, derivative=True)
            self.K.T[a:b, a:] = k
            np.multiply(h[0], k, out=square)
        _map_row_blocks(work, *KV.shape, block=ON_POINTS_BLOCK)
        if self.additive:
            self.parts = [_GaussianOfOneInput(p, q) for p, q in zip(self.polynomials, h[D + 2:2 * D + 2])]
            B = np.asfortranarray(np.column_stack([part.factor() for part in self.parts]))
            blas.dsyrk(h[D + 1] / D, B, beta=1., c=KV, lower=1, overwrite_c=1)
        KV[np.diag_indices(len(KV))] += V
        L = lower_factor(KV)
        self.hyperparameters = np.array(hyperparameters)
        return L

    def evaluated_at(self, hyperparameters):
        """Whether the last :py:meth:`factor` was at these hyperparameters."""
        return np.array_equal(self.hyperparameters, hyperparameters)

    def contraction(self, hyperparameters, G):
        """``kernel.contraction`` at the hyperparameters of the last :py:meth:`factor`; reads the upper triangle of ``G``."""
        h, D, W = np.asarray(hyperparameters, dtype=float), self.x.shape[1], self.W
        out, z = np.zeros(len(h)), self.x / h[1:D + 1]

        def work(a, b):
            W.T[a:b, a:] *= G[a:b, a:]
            k = self.K.T[a:b, a:]
            k *= G[a:b, a:]
            corner = k[:, :b - a]
            return 2. * (np.triu(corner, 1).sum() + k[:, b - a:].sum()) + np.trace(corner)
        out[0] = sum(_map_row_blocks(work, *W.shape, block=ON_POINTS_BLOCK))
        Wz = blas.dsymm(1., W, np.asfortranarray(np.column_stack([z, np.ones(len(z))])), lower=1)
        out[1:D + 1] = 2. * h[0] / h[1:D + 1] * (np.einsum('ij,i->j', z * z, Wz[:, D]) -
                                                np.einsum('ij,ij->j', z, Wz[:, :D]))
        self.hyperparameters = None         # W and K are used up
        if self.additive:
            GT, a = blas.dsymm(1., G.T, np.asfortranarray(np.column_stack([part.T for part in self.parts])), lower=1), 0
            for i, part in enumerate(self.parts):
                value, slope = part.contraction(dense_product(part.T.T, GT[:, a:a + part.r]))
                a += part.r
                out[D + 1] += value / D
                out[D + 2 + i] = h[D + 1] / D * slope
        return out


# what GP(kernel_function=name) makes of a name
NAMED = {"matern52": lambda: StationaryKernel(2.5), "rbf": lambda: StationaryKernel(np.inf),
         "additive": lambda: AdditiveKernel(2.5)}
