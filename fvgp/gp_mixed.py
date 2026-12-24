"""Dense Gaussian processes on the GPU: factored in single precision, as accurate as in double precision.

GPUs multiply matrices in float32 2 to 32 times as fast as in float64, but float32 alone is not enough for
A = K + V: its rounding errors, relative to a large signal variance, are divided by a small noise. For smooth
functions the factorization even fails. Three steps make it accurate; only O(n^3) work is in float32, and only
O(n^2) work in float64.

**1. The large part of K goes first, in float64.** The first ``PIVOTS`` rows of the Cholesky factor are those of
points p chosen by pivoting: always the one whose variance, given the ones before, is the largest. With
L_p L_p^T = A_pp and U = A_rp L_p^-T for the remaining points r, what is left to factor is

    S = A_rr - U U^T,

the covariance of the remaining points given the chosen ones. For a kernel as smooth as a Gaussian process
prior is, S is hundreds of times smaller than K, so rounding S to float32 loses hundreds of times less.

**2. The factorization of S in float32,** L L^T = S - E, by halves, so that nearly all of it is matrix products.

**3. The remaining error is removed with products in float64.** Let F = L^-1 S L^-T - 1, which would be 0
without rounding.

- Solves: x <- x + (L L^T)^-1 (b - A x), iterative refinement, multiplies the error by |F| in every step.
- log|S| = 2 sum_i log L_ii + log|1 + F|, and log|1 + F| = tr F - |F|^2 / 2 + O(|F|^3). For a vector z of random
  signs tr F is the mean of z^T F z, and with u = L^-T z it is z^T F z = u^T S u - |L^T u|^2. That holds for any u,
  so an error of u itself matters to second order only. The z are always the same, so the likelihood stays a
  function of the hyperparameters. The size of the z^T F z, or |F|^2, the mean of |F z|^2, tells whether float32
  was enough. If not, :py:class:`NotAccurate` is raised and the caller works in float64.

The gradient takes K^-1 in float32, where the terms that cancel are summed in float64.

All is done in place, in the memory of one float32 matrix: a quarter of two float64 ones.
"""
import numpy as np

from loguru import logger

from .gp_dense import _is_non_pd, device_engine
from .gp_lin_alg import (_device_cholesky, _device_triangular_solve, _normalize_args, _to_device, _to_host,
                         dense_product)
from .kernels import _points

MIN_POINTS = 500      # below, float64 is as fast
PIVOTS = 128          # rows of the factor in float64, at most
CANDIDATES = 512      # random points among which the pivots are chosen
BLOCK = 512           # size of the diagonal blocks, which are factored and inverted by the library
CHUNK = 2048          # rows or columns per matrix product where only a triangle is needed
ROWS = 1024           # rows of K in float64 at a time
PROBES = 8            # random vectors for the log-determinant
MAX_ERROR = 0.1       # largest |F| (Frobenius norm) that is still corrected
SMALL_ERROR = 1e-2    # below, |F|^2 / 2 is not computed
MAX_STEPS = 6         # of iterative refinement
SOLVE_TOLERANCE = 1e-11
TRAINING_TOLERANCE = 1e-8
STAGNATION = 1e-6     # corrections this small that do not shrink any more are rounding errors of float64


class NotAccurate(Exception):
    """K + V is too ill-conditioned for a factorization in single precision."""


def mixed_engine(compute_device, args, n):
    """The GPU engine if a dense K + V of ``n`` points is to be factored in mixed precision, else None."""
    precision = _normalize_args(args).get("GPU_precision", "mixed")
    if precision not in ("mixed", "double"):
        raise ValueError(f"args['GPU_precision'] must be 'mixed' or 'double', not {precision!r}.")
    if compute_device != "gpu" or precision == "double" or n < MIN_POINTS: return None
    return device_engine(compute_device, args)


def evaluate(matrix, b, tolerance=SOLVE_TOLERANCE):
    """The factor of a matrix, (K+V)^-1 b and log|K + V|; None if single precision is not enough for it."""
    try:
        factor = MixedFactor(matrix)
        return factor, factor.solve(b, tolerance), factor.logdet()
    except Exception as e:
        if not (isinstance(e, NotAccurate) or _is_non_pd(e)): raise
        logger.debug("Mixed precision is not accurate enough, working in float64: {}", e)
        return None


def _subtract_product(target, a, b):
    """target -= a @ b, without a temporary matrix in torch."""
    if hasattr(target, "addmm_"): target.addmm_(a, b, alpha=-1)
    else: target -= a @ b  # pragma: no cover - needs cupy and a GPU


def _half(a, b):
    """A multiple of BLOCK in the middle of a:b, counted from a."""
    return a + max(1, (b - a + BLOCK - 1) // BLOCK // 2) * BLOCK


def _lower_update(A, a, b, X):
    """A[a:b, a:b] -= X X^T, the lower triangle (and a little more)."""
    if b - a <= CHUNK:
        _subtract_product(A[a:b, a:b], X, X.T)
        return
    m = _half(a, b)
    _lower_update(A, a, m, X[:m - a])
    _subtract_product(A[m:b, a:m], X[m - a:], X[:m - a].T)
    _lower_update(A, m, b, X[m - a:])


def _right_solve(A, a, b, X, inverses):
    """X <- X L[a:b, a:b]^-T."""
    if b - a <= BLOCK:
        X[:] = X @ inverses[a // BLOCK].T
        return
    m = _half(a, b)
    _right_solve(A, a, m, X[:, :m - a], inverses)
    _subtract_product(X[:, m - a:], X[:, :m - a], A[m:b, a:m].T)
    _right_solve(A, m, b, X[:, m - a:], inverses)


def factor(A, a, b, inverses, identity, engine):
    """A[a:b, a:b] <- its Cholesky factor, by halves; appends the inverses of the diagonal blocks. The
    upper triangle is not touched, except in the diagonal blocks, where it becomes 0."""
    if b - a <= BLOCK:
        A[a:b, a:b] = _device_cholesky(A[a:b, a:b], engine)
        inverses.append(_device_triangular_solve(A[a:b, a:b], identity[:b - a, :b - a], engine))
        return
    m = _half(a, b)
    factor(A, a, m, inverses, identity, engine)
    _right_solve(A, a, m, A[m:b, a:m], inverses)
    _lower_update(A, m, b, A[m:b, a:m])
    factor(A, m, b, inverses, identity, engine)


def _invert(A, a, b, inverses):
    """A[a:b, a:b] <- L^-1 by halves: [[P, 0], [Q, R]]^-1 = [[P^-1, 0], [-R^-1 Q P^-1, R^-1]]."""
    if b - a <= BLOCK:
        A[a:b, a:b] = inverses[a // BLOCK]
        return
    m = _half(a, b)
    _invert(A, a, m, inverses)
    _invert(A, m, b, inverses)
    Q = A[m:b, a:m]
    # column j of Q P^-1 needs only the columns of Q from j on, and row i of R^-1 Q the rows up to i
    for c in range(0, m - a, CHUNK):
        d = min(c + CHUNK, m - a)
        Q[:, c:d] = Q[:, c:] @ A[a + c:m, a + c:a + d]
    for d in range(b - m, 0, -CHUNK):
        c = max(d - CHUNK, 0)
        Q[c:d] = -(A[m + c:m + d, m:m + d] @ Q[:d])


def invert(A, inverses):
    """The lower triangle of A holds L; it becomes that of (L L^T)^-1, and so does the upper one."""
    n = len(A)
    for a in range(0, n, BLOCK): A[a:a + BLOCK, a + BLOCK:] = 0.0
    _invert(A, 0, n, inverses)
    # W^T W for W = L^-1: block row i needs only the rows of W from i on
    for a in range(0, n, BLOCK):
        b = min(a + BLOCK, n)
        row = A[a:, a:b].T @ A[a:, :b]
        A[a:b, :b] = row
        A[:a, a:b] = row[:, :a].T


class _Arrays:
    """The array library of the GPU, with the few things that torch and cupy call differently."""

    def __init__(self, engine, args):
        self.engine, self.args = engine, args
        if engine == "torch":
            import torch
            from .gp_lin_alg import _torch_gpu_device
            self.xp, self.where = torch, {"device": _torch_gpu_device(args)}
        else:  # pragma: no cover - needs cupy and a GPU
            import cupy
            self.xp, self.where = cupy, {}

    def empty(self, *shape, single=False):
        return self.xp.empty(shape, dtype=self.xp.float32 if single else self.xp.float64, **self.where)

    def zeros(self, *shape):
        return self.xp.zeros(shape, dtype=self.xp.float64, **self.where)

    def put(self, array):
        return _to_device(np.ascontiguousarray(array), self.engine, self.args)

    def get(self, array):
        return _to_host(array, self.engine)

    def single(self, x): return x.to(self.xp.float32) if self.engine == "torch" else x.astype(self.xp.float32)

    def double(self, x): return x.to(self.xp.float64) if self.engine == "torch" else x.astype(self.xp.float64)

    def copy(self, x): return x.clone() if self.engine == "torch" else x.copy()

    def join(self, parts, axis): return self.xp.cat(parts, axis) if self.engine == "torch" else self.xp.concatenate(parts, axis)

    def solve(self, L, b, transposed=False): return _device_triangular_solve(L, b, self.engine, transposed)


def _pivots(column, diagonal, rank):
    """Up to ``rank`` steps of a pivoted Cholesky factorization: the indices of the pivots."""
    residual = np.array(diagonal, dtype=float)
    L, chosen = np.zeros((rank, len(residual))), []
    smallest = 1e-10 * residual.max()
    for k in range(rank):
        j = int(residual.argmax())
        if residual[j] <= smallest: break
        L[k] = (column(j) - L[:k, j] @ L[:k]) / np.sqrt(residual[j])
        residual -= L[k] ** 2
        residual[chosen + [j]] = 0.0
        chosen.append(j)
    return chosen


class _Matrix:
    """K + diag(V) in float64, never held on the GPU as a whole. The points are in the order ``order``:
    the ``rank`` pivots first."""

    def _order(self, arrays, V, n, rank):
        self.arrays, self.n = arrays, n
        some = np.sort(np.random.default_rng(0).permutation(n)[:CANDIDATES])
        pivots = some[self._choose(some, min(rank, max(n // 32, 1)))]
        rest = np.ones(n, dtype=bool)
        rest[pivots] = False
        self.rank, self.order = len(pivots), np.r_[pivots, np.flatnonzero(rest)].astype(int)
        self.V = arrays.put(np.asarray(V, dtype=float)[self.order])


class DefaultKernelMatrix(_Matrix):
    """The default kernel, computed on the GPU whenever it is needed."""

    def __init__(self, x, hyperparameters, V, engine, args, rank=PIVOTS):
        x, _, self.length_scales = _points(x, x, hyperparameters[1:])
        self.signal, self.size = float(hyperparameters[0]), len(hyperparameters)
        # distance^2 = |a|^2 + |b|^2 - 2 a^T b, in units in which the kernel is (1 + d) exp(-d)
        self.center, self.scale = x.mean(0), np.sqrt(3.0) / self.length_scales
        self.points = (x - self.center) * self.scale
        self._order(_Arrays(engine, args), V, len(x), rank)
        self.z = self.arrays.put(self.points[self.order])
        self.squares = (self.z * self.z).sum(1)

    def _choose(self, some, rank):
        z = self.points[some]

        def column(j):
            d = np.sqrt(((z - z[j]) ** 2).sum(1))
            return self.signal * (1.0 + d) * np.exp(-d)
        return _pivots(column, np.full(len(z), self.signal), rank)

    def _distances(self, z1, squares1, z2, squares2):
        squared = squares1[:, None] + squares2[None]
        _subtract_product(squared, 2.0 * z1, z2.T)
        squared[squared < 0.0] = 0.0
        return self.arrays.xp.sqrt(squared, out=squared)

    def _distance_rows(self, a, b, c, d):
        """The scaled distances of the points a:b to c:d."""
        return self._distances(self.z[a:b], self.squares[a:b], self.z[c:d], self.squares[c:d])

    def rows(self, a, b, c, d):
        """K[a:b, c:d]."""
        return self._matern(self._distance_rows(a, b, c, d))

    def _matern(self, distance):
        """The kernel of scaled distances, which are overwritten."""
        K = -distance
        self.arrays.xp.exp(K, out=K)
        distance += 1.0
        K *= distance
        K *= self.signal
        return K

    def cross(self, x_pred):
        """k(x, x_pred) for the data x."""
        z = self.arrays.put((np.asarray(x_pred, dtype=float) - self.center) * self.scale)
        return self._matern(self._distances(self.z, self.squares, z, (z * z).sum(1)))

    def product(self, u):
        """(K + V) u, from the lower triangle of K."""
        out = self.V[:, None] * u
        for a in range(0, self.n, ROWS):
            b = min(a + ROWS, self.n)
            K = self.rows(a, b, 0, b)
            out[a:b] += K @ u[:b]
            if a: out[:a] += K[:, :a].T @ u[a:b]
        return out

    def gradient(self, inverse, B):
        """sum_ij G_ij dK_ij/dh for G = (K+V)^-1 - B B^T / k, with the inverse in float32.

        dK_ij / dlength_l is exp(-d_ij) (z_il - z_jl)^2 times a constant, and for any matrix H

            sum_ij H_ij (z_i - z_j)^2 = sum_i z_i^2 (H 1)_i + sum_j z_j^2 (1^T H)_j - 2 z^T H z,

        so H_ij = G_ij exp(-d_ij) is formed once and the dimensions only cost products with vectors.
        The part of the signal variance follows from K = (K + V) - V.
        """
        xp, arrays, n, k = self.arrays.xp, self.arrays, self.n, B.shape[1]
        D = self.z.shape[1]
        z2, single = self.z * self.z, arrays.single(self.z)
        traces, quadratic, BKB = arrays.zeros(D), arrays.zeros(D), 0.0
        # the columns B, B z_l and B z_l^2
        weighted = arrays.join([B] + [B * self.z[:, [l]] for l in range(D)] + [B * z2[:, [l]] for l in range(D)], 1)
        for a in range(0, n, ROWS):
            b = min(a + ROWS, n)
            distance = self._distance_rows(a, b, 0, b)
            E = -distance
            xp.exp(E, out=E)
            E[:, :a] *= 2.0   # the lower triangle only: what is left of the diagonal block counts twice
            H = arrays.single(E)
            H *= inverse[a:b, :b]
            traces += (z2[a:b] * arrays.double(H.sum(1))[:, None]).sum(0) \
                + (z2[:b] * arrays.double(H.sum(0))[:, None]).sum(0) \
                - 2.0 * (self.z[a:b] * arrays.double(H @ single[:b])).sum(0)
            sums = (E @ weighted[:b]).reshape(b - a, 2 * D + 1, k)
            own = weighted[a:b].reshape(b - a, 2 * D + 1, k)
            first, second = slice(1, D + 1), slice(D + 1, None)
            quadratic += (own[:, second] * sums[:, :1] + own[:, :1] * sums[:, second]
                          - 2.0 * own[:, first] * sums[:, first]).sum((0, 2))
            distance *= E
            BKB = BKB + (B[a:b] * (sums[:, 0] + distance @ B[:b])).sum()
        gradient = np.zeros(self.size)
        trace = n - float((self.V * arrays.double(inverse.diagonal())).sum())
        gradient[0] = trace / self.signal - float(BKB) / k
        gradient[1:D + 1] = self.signal * arrays.get(traces - quadratic / k) / self.length_scales
        return gradient


class HostMatrix(_Matrix):
    """Any other kernel: K is on the host."""

    def __init__(self, K, V, engine, args, rank=PIVOTS):
        self.K = K
        self._order(_Arrays(engine, args), V, len(K), rank)
        self.device_order = self.arrays.put(self.order)

    def _choose(self, some, rank):
        return _pivots(lambda j: self.K[some[j], some], self.K[some, some], rank)

    def rows(self, a, b, c, d):
        return self.arrays.put(self.K[self.order[a:b]])[:, self.device_order[c:d]]

    def product(self, u):
        host = np.empty(tuple(u.shape))
        host[self.order] = self.arrays.get(u)
        return self.arrays.put(dense_product(self.K, host)[self.order]) + self.V[:, None] * u


class MixedFactor:
    """The factorization of a :py:class:`_Matrix`, with the interface of :py:class:`fvgp.gp_dense.DenseFactor`."""

    def __init__(self, matrix):
        self.matrix, self.arrays, self.n, self.rank = matrix, matrix.arrays, matrix.n, matrix.rank
        self.engine, self.args = self.arrays.engine, self.arrays.args
        self.m = self.n - self.rank
        self.error, self._logdet, self.inverted = None, None, False
        xp, r = self.arrays.xp, self.rank
        corner = matrix.rows(0, r, 0, r)
        steps = xp.arange(r, **self.arrays.where)
        corner[steps, steps] += matrix.V[:r]
        self.Lp = _device_cholesky(corner, self.engine)
        self.U = self.arrays.solve(self.Lp, matrix.rows(0, r, r, self.n)).T
        self.A = self.arrays.empty(self.n, self.n, single=True)
        self.S = self.A[r:, r:]
        for a in range(0, self.m, ROWS):
            b = min(a + ROWS, self.m)
            rows = matrix.rows(r + a, r + b, r, r + b)
            _subtract_product(rows, self.U[a:b], self.U[:b].T)
            steps = xp.arange(b - a, **self.arrays.where)
            rows[steps, a + steps] += matrix.V[r + a:r + b]
            self.S[a:b, :b] = rows
        self.inverses = []
        factor(self.S, 0, self.m, self.inverses, xp.eye(BLOCK, dtype=xp.float32, **self.arrays.where), self.engine)
        diagonals = [self.arrays.get(L.diagonal()).astype(float) for L in (self.Lp, self.S)]
        self.log_diagonal = 2.0 * float(np.sum(np.log(np.concatenate(diagonals))))

    # ---- with the approximate factor
    def _forward_single(self, x):
        """x <- L^-1 x, in float32."""
        for a in range(0, self.m, BLOCK):
            b = min(a + BLOCK, self.m)
            x[a:b] = self.inverses[a // BLOCK] @ x[a:b]
            if b < self.m: _subtract_product(x[b:], self.S[b:, a:b], x[a:b])
        return x

    def _backward_single(self, x):
        """x <- L^-T x, in float32."""
        for a in reversed(range(0, self.m, BLOCK)):
            b = min(a + BLOCK, self.m)
            x[a:b] = self.inverses[a // BLOCK].T @ x[a:b]
            if a: _subtract_product(x[:a], self.S[a:b, :a].T, x[a:b])
        return x

    def _forward(self, b):
        """The factor's inverse times b: the float64 part and the float32 part."""
        first = self.arrays.solve(self.Lp, b[:self.rank])
        return first, self._forward_single(self.arrays.single(b[self.rank:] - self.U @ first))

    def _backward(self, first, second):
        second = self.arrays.double(self._backward_single(second))
        return self.arrays.join([self.arrays.solve(self.Lp, first - self.U.T @ second, transposed=True), second], 0)

    def _transposed_product(self, u):
        """L^T u in float64."""
        t = self.arrays.zeros(*u.shape)
        for a in range(0, self.m, ROWS):
            b = min(a + ROWS, self.m)
            t[:b] += self.arrays.double(self._factor_rows(a, b)).T @ u[a:b]
        return t

    def _product(self, t):
        """L t in float64."""
        r = self.arrays.zeros(*t.shape)
        for a in range(0, self.m, ROWS):
            b = min(a + ROWS, self.m)
            r[a:b] = self.arrays.double(self._factor_rows(a, b)) @ t[:b]
        return r

    def _factor_rows(self, a, b):
        """L[a:b, :b]; above the diagonal of S there is something else than 0."""
        rows = self.arrays.copy(self.S[a:b, :b])
        rows[:, a:] = self.arrays.xp.tril(rows[:, a:])
        return rows

    # ---- corrected
    @property
    def likelihood_error(self):
        """Standard error of the log-likelihood: half that of the mean of ``PROBES`` traces."""
        return 0.5 * self.error / np.sqrt(PROBES)

    def _probes(self):
        """u = L^-T z, continued to the pivots such that (K + V) u is 0 there and S u elsewhere."""
        z = np.random.default_rng(0).integers(0, 2, (self.m, PROBES)) * 2.0 - 1.0
        return self._backward(self.arrays.zeros(self.rank, PROBES), self.arrays.put(z.astype(np.float32)))

    def _correct_logdet(self, u, Au):
        u, Su = u[self.rank:], Au[self.rank:]
        t = self._transposed_product(u)
        traces = self.arrays.get((u * Su).sum(0) - (t * t).sum(0))   # z^T F z for every z
        # their variance is 2 |F|^2, less the diagonal of F; where F could matter |F z|^2 is computed
        self.error, square = float(np.sqrt(np.mean(traces ** 2))), 0.0
        if self.error > SMALL_ERROR:
            Fz = self._forward_single(self.arrays.single(Su - self._product(t)))
            square = float((Fz * Fz).sum()) / PROBES
            self.error = np.sqrt(square)
        if not self.error <= MAX_ERROR: raise NotAccurate(f"single precision is off by {self.error:.1e}")
        self._logdet = self.log_diagonal + float(np.mean(traces)) - 0.5 * square

    def solve(self, b, tolerance=SOLVE_TOLERANCE):
        """(K+V)^-1 b in float64. The first call also does the products for the log-determinant."""
        assert not self.inverted, "the factor was overwritten by the inverse"
        xp, arrays = self.arrays.xp, self.arrays
        b = arrays.put(np.asarray(b, dtype=float)[self.matrix.order])
        scale = xp.sqrt((b * b).sum(0))   # float32 cannot hold very small numbers
        scale[scale == 0.0] = 1.0
        b = b / scale
        x, last = self._backward(*self._forward(b)), None
        for _ in range(MAX_STEPS):
            if self._logdet is None:
                u = self._probes()
                Ax = self.matrix.product(arrays.join([x, u], 1))
                self._correct_logdet(u, Ax[:, x.shape[1]:])
                Ax = Ax[:, :x.shape[1]]
            else: Ax = self.matrix.product(x)
            correction = self._backward(*self._forward(b - Ax))
            x += correction
            change = float(xp.sqrt((correction * correction).sum(0) / (x * x).sum(0).clip(1e-300)).max())
            if not change < (0.5 if last is None else 0.5 * last):
                if last is not None and last < STAGNATION: break   # at the limit of float64
                raise NotAccurate("the refinement does not converge")
            # the corrections shrink at a steady rate, so the next one tells the error that is left
            if change * (change if last is None else change / last) <= tolerance: break
            last = change
        out = np.empty(tuple(x.shape))
        out[self.matrix.order] = arrays.get(x * scale)
        return out

    def logdet(self):
        """log|K + V|."""
        if self._logdet is None:
            u = self._probes()
            self._correct_logdet(u, self.matrix.product(u))
        return self._logdet

    def posterior_mean(self, x_pred, KVinvY):
        """k(x, x_pred)^T (K+V)^-1 (y - m), with the kernel computed on the GPU."""
        KVinvY = self.arrays.put(KVinvY[self.matrix.order])
        return np.concatenate([self.arrays.get(self.matrix.cross(x_pred[a:a + CHUNK]).T @ KVinvY)
                               for a in range(0, len(x_pred), CHUNK)])

    def explained_variance(self, x_pred):
        """diag(k^T (K+V)^-1 k) for k = k(x, x_pred), computed on the GPU."""
        return np.concatenate([self._squared_norms(*self._forward(self.matrix.cross(x_pred[a:a + CHUNK])))
                               for a in range(0, len(x_pred), CHUNK)])

    def _squared_norms(self, first, second):
        return self.arrays.get((first * first).sum(0) + self.arrays.double(second * second).sum(0))

    def whitened(self, k):
        """W with W^T W = k^T (K+V)^-1 k, for k (n, p), as a float64 and a float32 part."""
        return self._forward(self.arrays.put(np.asarray(k, dtype=float)[self.matrix.order]))

    def quadratic_diagonal(self, k):
        """diag(k^T (K+V)^-1 k)."""
        return self._squared_norms(*self.whitened(k))

    def quadratic(self, k):
        """k^T (K+V)^-1 k."""
        first, second = self.whitened(k)
        second = self.arrays.double(second)
        return self.arrays.get(first.T @ first + second.T @ second)

    def inverse(self):
        """(K+V)^-1 in float32 on the GPU, in the order of the matrix. It takes the memory of the
        factor, which is gone afterwards."""
        if not self.inverted:
            self.logdet()
            r, single = self.rank, self.arrays.single
            invert(self.S, self.inverses)
            self.inverted, self.inverses = True, []
            # [[P + W S^-1 W^T, -W S^-1], [., S^-1]] with W = L_p^-T U^T and P = (L_p L_p^T)^-1
            W = self.arrays.solve(self.Lp, self.U.T, transposed=True)
            WS = single(W) @ self.S
            self.A[:r, r:], self.A[r:, :r] = -WS, -WS.T
            Li = self.arrays.solve(self.Lp, self.arrays.xp.eye(r, dtype=self.arrays.xp.float64, **self.arrays.where))
            self.A[:r, :r] = single(Li.T @ Li) + WS @ single(W).T
        return self.A


class MixedDerivative:
    """What :py:class:`fvgp.gp_dense.LikelihoodDerivative` is for a :py:class:`MixedFactor`:
    2 dL/dK = (K+V)^-1 - B B^T / k. Uses up the factor."""

    def __init__(self, factor, B):
        self.matrix, self.arrays = factor.matrix, factor.arrays
        self.inverse = factor.inverse()
        self.B = np.asarray(B, dtype=float)
        self._host_G = None

    def default_kernel_gradient(self, x, hyperparameters):
        return self.matrix.gradient(self.inverse, self.arrays.put(self.B[self.matrix.order]))

    @property
    def host_G(self):
        if self._host_G is None:
            order = self.matrix.order
            G = np.empty(tuple(self.inverse.shape))
            for a in range(0, len(G), ROWS):
                rows = np.empty((len(order[a:a + ROWS]), len(G)))
                rows[:, order] = self.arrays.get(self.inverse[a:a + ROWS])
                rows -= self.B[order[a:a + ROWS]] @ self.B.T / self.B.shape[1]
                G[order[a:a + ROWS]] = rows
            self._host_G = G
        return self._host_G

    def noise_gradient(self, dV):
        """sum G dV/dh for a derivative given as a vector (the diagonal) or as a matrix."""
        if not np.any(dV): return 0.0
        if np.ndim(dV) == 2: return float(np.einsum('ij,ij->', self.host_G, dV))
        diagonal = np.empty(len(dV))
        diagonal[self.matrix.order] = self.arrays.get(self.inverse.diagonal())
        return float((diagonal - (self.B ** 2).mean(1)) @ dV)
