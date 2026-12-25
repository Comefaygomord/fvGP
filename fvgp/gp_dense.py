"""One dense marginal-likelihood evaluation, on the CPU or entirely on the GPU.

Training needs K + V at trial hyperparameters for three things: the solve (K+V)^-1 (y - m), the
log-determinant, and, for the gradient, the matrix

    G = dL/dK = 1/2 ((K+V)^-1 - alpha alpha^T),   dL/dh = sum_ij G_ij dK_ij/dh.

G is the same for every hyperparameter, so the gradient costs one explicit inverse, O(N^3), and
then O(N^2) per hyperparameter; solving with every dK/dh would be O(N^3) each.

:py:class:`DenseFactor` holds the Cholesky factor and derives these from it. On the GPU the factor
never leaves the device: only y - m goes there and (K+V)^-1 (y - m) and the gradient come back.
With the default kernel even K is computed there; any other kernel's K is sent once.
"""
import numpy as np
from scipy.linalg import blas, lapack

from .gp_lin_alg import (NonPositiveDefiniteError, _device_cholesky, _device_copy, _device_triangular_solve,
                         _double_precision_engine, _non_pd_message, _normalize_args,
                         _short_non_pd_message, _to_device, _to_host,
                         calculate_Chol_factor, calculate_Chol_logdet, calculate_Chol_solve,
                         calculate_inv_from_chol)
from .kernels import _map_row_blocks, _points

_DEVICE_ROWS = 2048   # rows per block on the GPU, which bounds the temporaries
PAIRS_MAX_POINTS = 1000   # up to here PairDistances is faster than the kernel in threaded row blocks
_PAIRS_BLOCK = 1 << 17   # numbers per chunk in PairDistances
ON_POINTS_BLOCK = 1 << 16   # entries per block for the kernels that can be put on fixed points, several arrays at once
_DEVICE_BLOCK = 512   # size of the diagonal blocks in the inverse on the GPU


def device_engine(compute_device, args):
    """The GPU engine if every Cholesky step is to run on the GPU, else None: with the steps split
    between the devices (``args["Chol_solve_compute_device"]``, ...) the factor has to travel anyway."""
    args = _normalize_args(args)
    steps = ("Chol_factor_compute_device", "Chol_solve_compute_device", "Chol_logdet_compute_device")
    if any(args.get(step, compute_device) != "gpu" for step in steps): return None
    return _double_precision_engine(args)


def _array_module(engine, args):
    """The module of the engine, and the keyword arguments that make a float64 array on its device."""
    if engine == "torch":
        import torch
        from .gp_lin_alg import _torch_gpu_device
        return torch, {"dtype": torch.float64, "device": _torch_gpu_device(args)}
    import cupy  # pragma: no cover - needs cupy and a GPU
    return cupy, {"dtype": cupy.float64}  # pragma: no cover - needs cupy and a GPU


def _distance_blocks(x, length_scales, xp):
    """(start, end, sqrt(3) * scaled distances of rows start:end to all rows) for the points ``x``."""
    for a in range(0, len(x), _DEVICE_ROWS):
        block = x[a:a + _DEVICE_ROWS]
        squared = 0.0
        for i, length in enumerate(length_scales):
            difference = (block[:, i][:, None] - x[:, i][None, :]) / float(length)
            squared = squared + difference * difference
        yield a, a + len(block), xp.sqrt(3.0 * squared)


def _device_matern_factor(x, hyperparameters, V, engine, args):
    """Cholesky factor of the default kernel plus the noise ``V``, computed on the GPU."""
    xp, new = _array_module(engine, args)
    x, _, length_scales = _points(x, x, hyperparameters[1:])
    x = _to_device(x, engine, args)
    KV = xp.empty((len(x), len(x)), **new)
    for a, b, d in _distance_blocks(x, length_scales, xp):
        KV[a:b] = float(hyperparameters[0]) * (1.0 + d) * xp.exp(-d)
    diagonal = xp.arange(len(x))
    KV[diagonal, diagonal] += _to_device(np.asarray(V, dtype=float), engine, args)
    return _device_cholesky(KV, engine)


def _device_matern_contraction(x, hyperparameters, G, engine, args):
    """:py:func:`fvgp.kernels.matern_anisotropic_diff1_contraction` on the GPU."""
    xp, _ = _array_module(engine, args)
    x, _, length_scales = _points(x, x, hyperparameters[1:])
    x = _to_device(x, engine, args)
    gradient = np.zeros(len(hyperparameters))
    for a, b, d in _distance_blocks(x, length_scales, xp):
        W = G[a:b] * xp.exp(-d)
        gradient[0] += float((W * (1.0 + d)).sum())
        for i, length in enumerate(length_scales):
            difference = x[a:b, i][:, None] - x[:, i][None, :]
            gradient[i + 1] += 3.0 * hyperparameters[0] / length ** 3 * float((W * difference * difference).sum())
    return gradient


class DenseFactor:
    """Cholesky factor of K + V, on the host (``engine`` None) or on the GPU."""

    def __init__(self, factor, engine, compute_device, args):
        self.factor, self.engine, self.compute_device, self.args = factor, engine, compute_device, args

    @classmethod
    def of_matrix(cls, KV, compute_device="cpu", args=None, overwrite=False):
        """From K + V, which is destroyed with ``overwrite``."""
        engine = device_engine(compute_device, args)
        if engine is None:
            return cls(calculate_Chol_factor(KV, compute_device, args, overwrite), None, compute_device, args)
        try:
            return cls(_device_cholesky(_to_device(KV, engine, args), engine), engine, compute_device, args)
        except Exception as e:
            if _is_non_pd(e): raise NonPositiveDefiniteError(_non_pd_message(KV, e)) from e
            raise

    @classmethod
    def of_default_kernel(cls, x, hyperparameters, V, engine, args=None):
        """K + V for the default kernel and a noise vector, never formed on the host."""
        try:
            return cls(_device_matern_factor(x, hyperparameters, V, engine, args), engine, "gpu", args)
        except Exception as e:
            if _is_non_pd(e):
                raise NonPositiveDefiniteError(_short_non_pd_message(e)) from e
            raise

    @classmethod
    def of_factor(cls, factor, compute_device="cpu", args=None):
        """From an existing factor on the host."""
        engine = device_engine(compute_device, args)
        if engine is not None: factor = _device_copy(factor, engine, args)
        return cls(factor, engine, compute_device, args)

    def solve(self, b):
        if self.engine is None: return calculate_Chol_solve(self.factor, b, self.compute_device, self.args)
        y = _device_triangular_solve(self.factor, _to_device(np.array(b, dtype=float), self.engine, self.args), self.engine)
        return _to_host(_device_triangular_solve(self.factor, y, self.engine, transposed=True), self.engine)

    def logdet(self):
        if self.engine is None: return calculate_Chol_logdet(self.factor, self.compute_device, self.args)
        return 2.0 * float(np.sum(np.log(_to_host(self.factor.diagonal(), self.engine))))

    def inverse(self, triangle=False):
        """The explicit inverse, symmetric, where the factor is; with ``triangle`` its upper triangle
        and anything below."""
        if self.engine is None:
            return calculate_inv_from_chol(self.factor, self.compute_device, self.args, triangle)
        return _device_inverse(self.factor, self.engine, self.args)


def _invert_lower(L, W, a, b, engine, xp, new):
    """W[a:b, a:b] = L[a:b, a:b]^-1 by halves.

    Not a function inside :py:func:`_device_inverse`: one that calls itself refers to itself, and that
    cycle kept L and W on the GPU after every gradient, until Python's garbage collector ran.
    """
    if b - a <= _DEVICE_BLOCK:
        W[a:b, a:b] = _device_triangular_solve(L[a:b, a:b], xp.eye(b - a, **new), engine)
        return
    m = (a + b) // 2
    _invert_lower(L, W, a, m, engine, xp, new)
    _invert_lower(L, W, m, b, engine, xp, new)
    W[m:b, a:m] = -(W[m:b, m:b] @ (L[m:b, a:m] @ W[a:m, a:m]))


def _device_inverse(L, engine, args):
    """(L L^T)^-1 on the GPU, in the memory of one matrix besides L.

    First W = L^-1, by halves: [[A, 0], [B, C]]^-1 = [[A^-1, 0], [-C^-1 B A^-1, C^-1]]. Then the
    lower half of W^T W, one block row after the other: row i needs only the rows from i on, so it
    can overwrite W. Both steps are matrix products, which GPUs do best, and take about n^3
    operations; solving with the identity takes 2 n^3.
    """
    xp, new = _array_module(engine, args)
    n = len(L)
    W = xp.zeros((n, n), **new)
    _invert_lower(L, W, 0, n, engine, xp, new)
    for a in range(0, n, _DEVICE_BLOCK):
        b = min(a + _DEVICE_BLOCK, n)
        row = W[a:, a:b].T @ W[a:, :b]
        W[a:b, :b] = row
        W[:a, a:b] = row[:, :a].T
    return W


class PairDistances:
    """The default kernel on fixed points at many hyperparameters: what training a small GP repeats.

    (x_i - x_j)^2 does not depend on the hyperparameters, so it is computed once, per dimension and
    for the pairs i < j only. An evaluation is then a weighted sum and one exponential per pair, and
    the gradient reuses both. For ``PAIRS_MAX_POINTS`` points and D dimensions the storage is
    N^2 / 2 (D + 3) numbers. The pairs are treated in chunks that fit the cache, on all threads.
    """

    def __init__(self, x):
        x = np.asarray(x, dtype=float)
        i, j = np.triu_indices(len(x), 1)
        self.n, self.pairs, self.hyperparameters = len(x), i * len(x) + j, None
        self.squares = [(column[i] - column[j]) ** 2 for column in x.T]
        self.distance, self.exponential = np.empty(len(i)), np.empty(len(i))

    def _chunks(self, work):
        return _map_row_blocks(work, len(self.pairs), len(self.squares) + 3, block=_PAIRS_BLOCK)

    def factor(self, hyperparameters, V):
        """Lower Cholesky factor of K + diag(V); keeps what :py:meth:`contraction` needs."""
        self.hyperparameters = None         # until the factorization has succeeded
        KV = np.zeros((self.n, self.n), order="F")
        # the upper triangle of the C-ordered transpose is the lower one of KV, which potrf reads
        entries, weights = KV.T.reshape(-1), 3.0 / np.asarray(hyperparameters[1:len(self.squares) + 1]) ** 2

        def work(a, b):
            distance = np.zeros(b - a)
            for square, weight in zip(self.squares, weights, strict=True): distance += square[a:b] * weight
            np.sqrt(distance, out=distance)
            self.distance[a:b] = distance
            exponential = np.exp(-distance, out=self.exponential[a:b])
            distance += 1.0
            distance *= exponential
            distance *= hyperparameters[0]
            entries[self.pairs[a:b]] = distance
        self._chunks(work)
        KV.reshape(-1, order="F")[::self.n + 1] = hyperparameters[0] + V
        L = lower_factor(KV)
        self.hyperparameters = np.array(hyperparameters)
        return L

    def evaluated_at(self, hyperparameters):
        """Whether the last :py:meth:`factor` was at these hyperparameters."""
        return np.array_equal(self.hyperparameters, hyperparameters)

    def contraction(self, hyperparameters, G):
        """:py:func:`fvgp.kernels.matern_anisotropic_diff1_contraction` at the ``hyperparameters`` of the
        last :py:meth:`factor`; reads the upper triangle of ``G``."""
        entries, D = G.reshape(-1), len(self.squares)

        def work(a, b):
            W = entries[self.pairs[a:b]]
            W *= self.exponential[a:b]
            return [np.einsum('i,i->', W, self.distance[a:b]) + W.sum()] + \
                [np.einsum('i,i->', W, square[a:b]) for square in self.squares]
        sums = np.sum(self._chunks(work), axis=0)
        gradient = np.zeros(len(hyperparameters))
        gradient[0] = np.trace(G) + 2.0 * sums[0]
        gradient[1:D + 1] = 6.0 * hyperparameters[0] / np.asarray(hyperparameters[1:D + 1]) ** 3 * sums[1:]
        return gradient


def lower_factor(KV):
    """Lower Cholesky factor of the column-major ``KV``, of which only the lower triangle is read, in its memory."""
    L, info = lapack.dpotrf(KV, lower=1, overwrite_a=1)
    if info != 0: raise NonPositiveDefiniteError(_short_non_pd_message(f"potrf info = {info}"))
    return L


def _is_non_pd(error):
    """Whether a factorization failed because of the matrix, and not, say, for lack of GPU memory."""
    return isinstance(error, np.linalg.LinAlgError) or type(error).__name__ in ("LinAlgError", "_LinAlgError")


class LikelihoodDerivative:
    """2 dL/dK = (K+V)^-1 - B B^T / k for the k columns ``B`` of (K+V)^-1 (y - m), with L the negative
    log marginal likelihood averaged over the columns. Overwrites ``inverse``, of which ``triangle``
    says that only the upper triangle is there, and so in the result."""

    def __init__(self, inverse, B, engine=None, args=None, triangle=False):
        self.engine, self.args = engine, args
        self._host_G = None
        if engine is None:
            def subtract(a, b):
                for column in B.T: inverse[a:b] -= np.multiply.outer(column[a:b] / B.shape[1], column)
            if triangle:   # of a C-ordered matrix the upper triangle, which is the lower one to BLAS
                for column in B.T: blas.dsyr(-1.0 / B.shape[1], column, lower=1, a=inverse.T, overwrite_a=1)
            else: _map_row_blocks(subtract, *inverse.shape)
            self.G = inverse
        else:
            B = _to_device(np.array(B, dtype=float), engine, args)
            for a in range(0, len(B), _DEVICE_BLOCK):   # B B^T at once would be a second matrix, or two
                inverse[a:a + _DEVICE_BLOCK] -= B[a:a + _DEVICE_BLOCK] @ B.T / B.shape[1]
            self.G = inverse

    def default_kernel_gradient(self, x, hyperparameters):
        """``sum G dK/dh`` for the default kernel on the GPU."""
        return _device_matern_contraction(x, hyperparameters, self.G, self.engine, self.args)

    @property
    def host_G(self):
        if self.engine is None: return self.G
        if self._host_G is None: self._host_G = _to_host(self.G, self.engine)
        return self._host_G

    def noise_gradient(self, dV):
        """``sum G dV/dh``, for a derivative given as a vector (the diagonal) or as a matrix."""
        if not np.any(dV): return 0.0
        if np.ndim(dV) == 2: return float(np.einsum('ij,ij->', self.host_G, dV))
        diagonal = self.G.diagonal() if self.engine is None else _to_host(self.G.diagonal(), self.engine)
        return float(diagonal @ dV)
