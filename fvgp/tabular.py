"""A kernel for tables of measurements: columns of different kinds, skewed, with steps and repeated values.

Boosted trees are the usual choice for such data, for two reasons. They only look at the order of the values in a
column, so a skewed column (prices, concentrations) needs no transformation, and they jump, where a smooth kernel
cannot follow. The kernel here has both properties and stays a covariance function, so that the error bars and
everything that is built on them remain those of a Gaussian process:

    k(x, x') = s_1 M_3/2(z, z'; l_1) + s_2 M_1/2(z, z'; l_2),    z = (x, g(x)).

- g(x) has the *normal score* of every coordinate: the rank of x_j among the data, as a share u in (0, 1), and then
  the quantile of the standard normal distribution at u. It does not change when a column is replaced by its
  logarithm. The coordinates themselves are kept beside it because the order alone forgets the distances. A kernel
  of z is a covariance function of x, whatever the map z(x).
- M_3/2 is the Matern kernel that ``GP`` uses by default, for the trend. M_1/2 = exp(-d) is the covariance of
  functions that are continuous but nowhere differentiable: rough parts and steps.
- Every coordinate of z has its own length scale in each of the two, 4 D + 2 hyperparameters. The likelihood turns
  off what does not help by a long length scale.

dev/tabular.md has the measurements, against boosted trees and against the alternatives that were tried.
"""
import copy

import numpy as np
from scipy.linalg import blas
from scipy.special import ndtri

from .gp_dense import ON_POINTS_BLOCK, lower_factor
from .gp_lin_alg import dense_product
from .kernels import _map_row_blocks
from .weak_prior import ranges

GROWTH = 1.2        # the ranks are taken again once the data have grown by this factor


def _distances(a, b):
    """
    Euclidean distances from one matrix product, much faster than one coordinate after the other when there are many.

    |a - b|^2 = |a|^2 + |b|^2 - 2 a.b has an absolute error of about 1e-16 (|a|^2 + |b|^2), which is too much for
    close points: exp(-d) would turn 1e-16 into 1e-8. The few pairs that close are computed again, directly.
    """
    center = b.mean(axis=0)
    same, a, b = a is b, a - center, b - center
    squares_a, squares_b = np.einsum("ij,ij->i", a, a), np.einsum("ij,ij->i", b, b)
    d = np.ascontiguousarray(dense_product(b, a.T).T)

    def work(i, j):
        size = squares_a[i:j, None] + squares_b
        block = d[i:j]
        block *= -2.0
        block += size
        size *= 1e-8
        row, column = np.nonzero(block < size)
        difference = a[row + i] - b[column]
        block[row, column] = np.einsum("ij,ij->i", difference, difference)
        np.sqrt(block, out=block)
    _map_row_blocks(work, *d.shape)
    if same: np.fill_diagonal(d, 0.0)
    return d


def _smooth(d):
    """The Matern kernel with nu = 3/2 of the scaled distance d, and its slope -dk/dd / d."""
    d = np.sqrt(3.0) * d
    e = np.exp(-d)
    return (1.0 + d) * e, 3.0 * e


def _rough(d):
    """The same for nu = 1/2. The slope is infinite at d = 0, where it only ever multiplies zero."""
    e = np.exp(-d)
    return e, np.divide(e, d, out=np.zeros_like(e), where=d > 0.0)


class TabularKernel:
    """
    The kernel of :py:mod:`fvgp.tabular`; use it as ``GP(x, y, kernel_function="tabular")``.

    Hyperparameters: ``[s_1, l_1 (2 D), s_2, l_2 (2 D)]``: for the smooth and then for the rough part the signal
    variance, D length scales for the coordinates and D for their normal scores. Mean and noise functions use the
    indices after these.

    The ranks come from the data. ``GP`` takes them when it is made, and again when an append has made the data
    larger by a factor of ``GROWTH`` since; in between, new points are placed among the known ones, which leaves the
    covariances of the old points as they are and the append cheap. Between two data points the normal score is
    interpolated, and beyond the data it is that of the outermost point.
    """

    SUBSET_MIN_POINTS = 900         # from here on the first iterations are done on half of the points, at most SUBSET_POINTS
    SUBSET_POINTS = 1250
    MAX_ITER = 35                   # iterations of GP.train by default; more improve the likelihood, not the predictions
    MAX_ITER_AFTER_SUBSET = 15      # on all the data, after those on the half

    def __init__(self):
        self.x = self.tables = None

    # ---- the data ----------------------------------------------------------------------------------------
    def for_data(self, x):
        """This kernel if its ranks suit the data ``x``, else a copy with those of ``x``."""
        x = np.asarray(x, dtype=float)
        if self.x is not None and len(self.x) <= len(x) <= GROWTH * len(self.x) and \
                np.array_equal(x[:len(self.x)], self.x): return self
        kernel = copy.copy(self)
        kernel.x, kernel.tables = x.copy(), []
        for column in x.T:
            values, counts = np.unique(column, return_counts=True)
            kernel.tables.append((values, ndtri((np.cumsum(counts) - 0.5 * counts) / len(x))))
        return kernel

    def features(self, x):
        """z(x) = (x, g(x)), shape (len(x), 2 D)."""
        if self.tables is None:
            raise ValueError("The ranks come from the data: use the kernel in a GP, or for_data(x).")
        x = np.asarray(x, dtype=float)
        return np.column_stack([x] + [np.interp(column, *table) for column, table in zip(x.T, self.tables)])

    # ---- the kernel --------------------------------------------------------------------------------------
    def _parts(self, hyperparameters, width):
        """(function, index of its signal variance, signal variance, length scales) of both parts."""
        h = np.asarray(hyperparameters, dtype=float)
        if len(h) < 2 * (width + 1):
            raise IndexError(f"The tabular kernel needs {2 * (width + 1)} hyperparameters, got {len(h)}.")
        return [(function, i, h[i], h[i + 1:i + 1 + width]) for function, i in ((_smooth, 0), (_rough, width + 1))]

    def __call__(self, x1, x2, hyperparameters):
        """k(x1, x2), shape (len(x1), len(x2))."""
        z1 = self.features(x1)
        z2 = z1 if x2 is x1 else self.features(x2)
        K = np.zeros((len(z1), len(z2)))
        for function, _, s, lengths in self._parts(hyperparameters, z1.shape[1]):
            scaled = z1 / lengths
            d = _distances(scaled, scaled if z2 is z1 else z2 / lengths)

            def work(a, b): K[a:b] += s * function(d[a:b])[0]
            _map_row_blocks(work, *K.shape)
        return K

    def contraction(self, x, hyperparameters, G):
        """
        ``sum_ij G_ij dk(x_i, x_j)/dh`` for every hyperparameter h and a symmetric matrix ``G``.

        With E the slope of a part, dk/dl_j = s E (z_j - z'_j)^2 / l_j^3. For the symmetric W = G * E and w = W 1,

            sum_ab W_ab (z_a - z_b)^2 = 2 sum_a w_a z_a^2 - 2 sum_a z_a (W z)_a,

        so one matrix product with z serves all length scales of a part.
        """
        z = self.features(x)
        z -= z.mean(axis=0)
        gradient, W = np.zeros(len(hyperparameters)), np.empty((len(z), len(z)))
        for function, i, s, lengths in self._parts(hyperparameters, z.shape[1]):
            scaled = z / lengths
            d = _distances(scaled, scaled)

            def work(a, b):
                k, slope = function(d[a:b])
                np.multiply(G[a:b], slope, out=W[a:b])
                return np.einsum("ij,ij->", G[a:b], k), W[a:b].sum(axis=1)
            results = _map_row_blocks(work, *W.shape)
            gradient[i] = sum(r[0] for r in results)
            w = np.concatenate([r[1] for r in results])
            squares = np.einsum("i,ij,ij->j", w, z, z) - np.einsum("ij,ij->j", z, dense_product(W, z))
            gradient[i + 1:i + 1 + z.shape[1]] = 2.0 * s * squares / lengths ** 3
        return gradient

    def on_points(self, x):
        """The kernel on fixed points, for training: see :py:class:`_OnPoints`."""
        return _OnPoints(self, x)

    # ---- hyperparameters ---------------------------------------------------------------------------------
    @staticmethod
    def n_hyperparameters(input_dim):
        return 4 * input_dim + 2

    def _spread(self, x):
        spread = np.std(self.for_data(x).features(x), axis=0)
        return np.where(spread > 0.0, spread, 1.0)

    def default_hyperparameters(self, x, y):
        """Where training starts: both parts equal, every coordinate with the same small influence."""
        spread, variance = self._spread(x), float(np.var(y)) or 1.0
        return np.tile(np.append(0.5 * variance, spread * np.sqrt(len(spread))), 2)

    def typical_length_scales(self, x):
        """One value per hyperparameter, nan for the signal variances (:py:mod:`fvgp.weak_prior`)."""
        D, spread = x.shape[1], 3.5 * self._spread(x)           # 3.5 standard deviations: the range of evenly spread values
        smooth = np.sqrt(D) * np.concatenate([ranges(x), spread[D:]])
        return np.concatenate([[np.nan], smooth, [np.nan], np.sqrt(D) * spread])

    def hyperparameter_bounds(self, x, y):
        """Bounds for training on (x, y), shape (4 D + 2, 2)."""
        spread, variance = self._spread(x), float(np.var(y)) or 1.0
        lower, upper = np.append(1e-5 * variance, 1e-2 * spread), np.append(1e3 * variance, 3e3 * spread)
        return np.column_stack([np.tile(lower, 2), np.tile(upper, 2)])


class _OnPoints:
    """The kernel on the points it is trained on, at one set of hyperparameters after the other: what ``kernel(x, x, h)``
    and ``kernel.contraction(x, h, G)`` do, for less. The distances and exponentials of the matrix serve the gradient too, only
    one triangle of the symmetric matrices is touched, and their memory is used again. Matrices are column-major with a
    valid lower triangle; the rows of their transposes are the columns.
    """

    def __init__(self, kernel, x):
        z = kernel.features(x)
        self.kernel, self.z, self.hyperparameters, n = kernel, z - z.mean(axis=0), None, len(z)
        self.KV, *self.values = (np.zeros((n, n), order="F") for _ in range(3))
        self.slopes = [np.zeros((n, n), order="F") for _ in range(2)]

    def factor(self, hyperparameters, V):
        """Lower Cholesky factor of K + diag(V), in memory that the next call uses again."""
        self.hyperparameters, KV = None, self.KV
        for part, (function, _, s, lengths) in enumerate(self.kernel._parts(hyperparameters, self.z.shape[1])):
            K, slope = self.values[part], self.slopes[part]
            scaled = self.z / lengths
            blas.dsyrk(-2.0, np.asfortranarray(scaled), beta=0.0, c=K, lower=1, overwrite_c=1)
            squares = -0.5 * K.diagonal()

            def work(a, b):
                d = K.T[a:b, a:]
                size = squares[a:b, None] + squares[a:]
                d += size
                d[np.arange(b - a), np.arange(b - a)] = np.inf      # not one of the close pairs
                size *= 1e-8                                        # see _distances
                row, column = np.nonzero(d < size)
                difference = scaled[row + a] - scaled[column + a]
                d[row, column] = np.einsum("ij,ij->i", difference, difference)
                d[np.arange(b - a), np.arange(b - a)] = 0.0
                np.sqrt(d, out=d)
                d[:], slope.T[a:b, a:] = function(d)
                if part == 0: np.multiply(s, d, out=KV.T[a:b, a:])
                else: KV.T[a:b, a:] += s * d
            _map_row_blocks(work, *KV.shape, block=ON_POINTS_BLOCK)
        KV[np.diag_indices(len(KV))] += V
        L = lower_factor(KV)
        self.hyperparameters = np.array(hyperparameters)
        return L

    def evaluated_at(self, hyperparameters):
        """Whether the last :py:meth:`factor` was at these hyperparameters."""
        return np.array_equal(self.hyperparameters, hyperparameters)

    def contraction(self, hyperparameters, G):
        """``kernel.contraction`` at the hyperparameters of the last :py:meth:`factor`; reads the upper triangle of ``G``."""
        gradient, width = np.zeros(len(hyperparameters)), self.z.shape[1]
        right = np.asfortranarray(np.column_stack([self.z, np.ones(len(self.z))]))
        for part, (_, i, s, lengths) in enumerate(self.kernel._parts(hyperparameters, width)):
            K, W = self.values[part], self.slopes[part]

            def work(a, b):
                W.T[a:b, a:] *= G[a:b, a:]
                k = K.T[a:b, a:]
                k *= G[a:b, a:]
                corner = k[:, :b - a]
                return 2.0 * (np.triu(corner, 1).sum() + k[:, b - a:].sum()) + np.trace(corner)
            gradient[i] = sum(_map_row_blocks(work, *W.shape, block=ON_POINTS_BLOCK))
            Wz = blas.dsymm(1.0, W, right, lower=1)
            squares = np.einsum("i,ij,ij->j", Wz[:, -1], self.z, self.z) - np.einsum("ij,ij->j", self.z, Wz[:, :-1])
            gradient[i + 1:i + 1 + width] = 2.0 * s * squares / lengths ** 3
        self.hyperparameters = None         # K and W are used up
        return gradient
