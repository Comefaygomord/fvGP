"""Distributed solves and log-determinants for gp2Scale: ``linalg_mode="distributedCG"``.

In every other gp2Scale mode the workers evaluate the kernel, but K is then collected on the
client, which solves (K+V) x = b and estimates log|K+V| alone. Here K never leaves the workers.
Each worker keeps one strip of rows and the client only ever holds vectors, so the largest
problem is set by the memory of the whole cluster, not by that of one machine.

**Layout.** The points are put in a spatial order (:py:func:`spatial_order`) and cut into one
contiguous strip of rows per worker (:py:class:`RowStrip`, a dask actor), in proportion to the
workers' threads. With a compactly supported kernel, a strip then only touches the columns of
its own points and of a few points just outside, its *halo*. Only halo values travel during the
iteration.

**Solve.** Preconditioned conjugate gradients on all columns at once. The vectors live on the
workers; the client adds up the workers' partial dot products, computes the step lengths, and
passes halo values on. The recurrence is that of Chronopoulos and Gear (1989), which is
equivalent to standard CG and needs two round trips per iteration however many columns there
are. The recursive residual drifts from the true one, so the latter is computed at the end and
the solve is restarted from the current solution if it misses the tolerance.

**Preconditioner.** Block Jacobi: P consists of the diagonal blocks of K+V, for
``distributed_block_size`` neighboring points each. Every block lies within one strip, so
applying P^-1 needs no communication. The diagonal blocks of a positive definite matrix are
positive definite, so nothing can break down and there is only the block size to choose.

**Log-determinant.** For any S with S S^T = P, log|A| = log|P| + tr log(S^-1 A S^-T). The first
term is exact. The trace is estimated by stochastic Lanczos quadrature: for a random sign
vector g, CG started from r = S g runs the Lanczos process of S^-1 A S^-T on g, and its step
lengths are the entries of the tridiagonal matrix T whose eigenvalues and eigenvectors give
g^T log(.) g (Gardner et al., 2018, arXiv:1809.11165). So the probes are extra columns of the
solve for y - m and cost no additional round trip. A better preconditioner leaves less to
estimate.

Everything numerical is in :py:class:`RowStrip`, a plain class over plain arrays, which can be
used and tested without a cluster.
"""

import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sparse
from loguru import logger
from scipy.linalg import cho_solve, cholesky, solve_triangular

from .gp2Scale_covariance import evaluate_kernel, index_dtype_for, ranges
from .gp_lin_alg import lanczos_eigh

DISTRIBUTED_MODE = "distributedCG"


def spatial_order(x, leaf_size=64):
    """A permutation that puts points close in space close in the order.

    Recursive bisection at the median of the widest coordinate, each coordinate measured in
    units of its overall range. Contiguous pieces of the result are unions of few boxes.
    A list, i.e. points of a non-Euclidean space, keeps its order.
    """
    n = len(x)
    if isinstance(x, list): return np.arange(n)
    spread = np.ptp(x, axis=0)
    z = x / np.where(spread > 0, spread, 1.0)
    order = np.arange(n)
    stack = [(0, n)]
    while stack:
        start, end = stack.pop()
        if end - start <= leaf_size: continue
        part = order[start:end]
        points = z[part]
        values = points[:, np.argmax(np.ptp(points, axis=0))]
        middle = (end - start) // 2
        order[start:end] = part[np.argpartition(values, middle)]
        stack += [(start, start + middle), (start + middle, end)]
    return order


def strip_boundaries(n, weights):
    """Split ``range(n)`` into one non-empty (start, end) per weight, sized in proportion to it.

    With fewer points than weights only the first n strips are made.
    """
    weights = np.asarray(weights, dtype=float)[:n]
    k = len(weights)
    cuts = np.rint(np.cumsum(weights) / weights.sum() * n).astype(int)
    # at least one point for each strip, before and after every cut
    cuts = np.maximum.accumulate(np.maximum(cuts, np.arange(1, k + 1)) - np.arange(k)) + np.arange(k)
    cuts = np.minimum(cuts, n - k + np.arange(1, k + 1))
    return list(zip([0, *cuts[:-1].tolist()], cuts.tolist()))


##########################################################################
###################### worker side #######################################
##########################################################################
class RowStrip:
    """The rows ``start:end`` of K, in the spatial order, and the CG vectors that belong to them.

    Several matrices can be held at once, under a key each: the one of the current state and
    the one of a trial evaluation during training. The noise is not part of a stored matrix.
    """

    def __init__(self, x, order, start, end, kernel, k_n_params, batch_size, rowwise, threads=1):
        self.x = [x[i] for i in order] if isinstance(x, list) else x[order]
        self.start, self.end = start, end
        self.kernel, self.k_n_params = kernel, k_n_params
        self.batch_size, self.rowwise = batch_size, rowwise
        # K's products and the preconditioner release the GIL, so one worker can use all its threads
        self.pool = ThreadPoolExecutor(max(1, threads))
        self.threads = max(1, threads)
        self.matrices = {}
        self.selected, self.K, self.noise, self.pieces, self.blocks = None, None, None, [], []

    def assemble(self, key, hyperparameters, args, forget=()):
        """Evaluate this strip of K. Returns its halo (column indices), nnz, squared Frobenius
        norm and diagonal."""
        for old in forget:
            self.matrices.pop(old, None)
            if old == self.selected: self.selected, self.K, self.pieces, self.blocks = None, None, [], []
        n, m = len(self.x), self.end - self.start
        dtype = index_dtype_for(n, n)
        row_ranges = ranges(m, self.batch_size)
        col_ranges = [(0, n)] if self.rowwise else ranges(n, self.batch_size)

        def chunk(rows, cols):
            k = evaluate_kernel(self.kernel, self.x[self.start + rows[0]:self.start + rows[1]],
                                self.x[cols[0]:cols[1]], hyperparameters, self.k_n_params, args)
            k = sparse.csc_matrix(k)
            k.eliminate_zeros()
            # keep the occupied columns only: a chunk far from the strip then costs nothing
            occupied = np.flatnonzero(np.diff(k.indptr))
            return k[:, occupied].tocsr(), (occupied + cols[0]).astype(dtype)

        strips, columns = [], []
        for rows in row_ranges:
            parts = self._map(lambda cols: chunk(rows, cols), col_ranges)
            strips.append(sparse.hstack([k for k, _ in parts], format="csr"))
            columns.append(np.concatenate([c for _, c in parts]))
        occupied = np.unique(np.concatenate(columns))
        halo = occupied[(occupied < self.start) | (occupied >= self.end)]
        # local columns: this strip's own points first, then the halo
        for strip, cols in zip(strips, columns):
            own = (cols >= self.start) & (cols < self.end)
            local = np.where(own, cols - self.start, m + np.searchsorted(halo, cols)).astype(np.int32)
            strip.indices = local[strip.indices]
            strip.has_sorted_indices = False
            strip.resize(strip.shape[0], m + len(halo))
        K = strips[0] if len(strips) == 1 else sparse.vstack(strips, format="csr")
        del strips
        self.matrices[key] = K
        return halo, int(K.nnz), float(K.data @ K.data), K.diagonal()

    def rows(self, key):
        """The stored strip as (data, local column indices, indptr); see DistributedMatrix.tocsr."""
        K = self.matrices[key]
        return K.data, K.indices, K.indptr

    def select(self, key, noise):
        """Make K + diag(noise) the matrix of the calls that follow."""
        self.selected, self.K, self.noise = key, self.matrices[key], np.array(noise)
        self.blocks = []
        # contiguous pieces with about the same number of nonzeros, one per thread, sharing memory
        targets = np.linspace(0, self.K.nnz, self.threads + 1)[1:-1]
        cuts = np.unique(np.concatenate([[0], np.searchsorted(self.K.indptr, targets), [self.K.shape[0]]]))
        self.pieces = []
        for r0, r1 in zip(cuts[:-1], cuts[1:]):
            a, b = self.K.indptr[r0], self.K.indptr[r1]
            piece = sparse.csr_matrix((self.K.data[a:b], self.K.indices[a:b], self.K.indptr[r0:r1 + 1] - a),
                                      shape=(r1 - r0, self.K.shape[1]))
            self.pieces.append((r0, r1, piece))

    def factor(self, block_size):
        """Invert the diagonal blocks of the selected matrix, the preconditioner; returns log|P|.

        P^-1 is applied once per iteration. As a product with explicit inverses this took a tenth
        of the time of two triangular solves per block; that they are inverses only up to rounding
        does not matter in a preconditioner.
        """
        def invert(rows):
            r0, r1 = rows
            A = self.K[r0:r1, r0:r1].toarray()
            A[np.diag_indices_from(A)] += self.noise[r0:r1]
            L = cholesky(A, lower=True, check_finite=False)
            inverse = cho_solve((L, True), np.identity(r1 - r0), check_finite=False)
            return 2.0 * np.sum(np.log(np.diag(L))), 0.5 * (inverse + inverse.T)

        blocks = ranges(self.end - self.start, block_size)
        inverted = self._map(invert, blocks)
        # stacks of equal blocks, one stack per thread, and the smaller last block
        groups = [g for g in np.array_split(np.arange(len(blocks) - 1), self.threads) if len(g)]
        groups.append([len(blocks) - 1])
        self.blocks = [(blocks[g[0]][0], blocks[g[-1]][1], np.array([inverted[i][1] for i in g])) for g in groups]
        return float(sum(logdet for logdet, _ in inverted))

    def precondition(self, r):
        """P^-1 r."""
        u = np.empty_like(r)

        def one(group):
            r0, r1, inverses = group
            n_blocks, size = inverses.shape[:2]
            u[r0:r1] = np.matmul(inverses, r[r0:r1].reshape(n_blocks, size, -1)).reshape(r1 - r0, -1)

        if r.shape[1]: self._map(one, self.blocks)
        return u

    def _map(self, f, items):
        """f of every item, on this worker's threads."""
        return [f(item) for item in items] if self.threads == 1 else list(self.pool.map(f, items))

    def product(self, own, halo):
        """(K+V) v for this strip's rows, from v at its own points and at its halo."""
        v = np.concatenate([own, halo])
        out = np.empty((len(own), v.shape[1]))

        def one(piece):
            r0, r1, K = piece
            out[r0:r1] = K @ v

        self._map(one, self.pieces)
        out += self.noise[:, None] * own
        return out

    ################### conjugate gradients ###################
    def begin(self, b, send, probes=0, seed=None):
        """Start CG at x = 0 for the columns of ``b`` and ``probes`` random ones, S g.

        Returns the partial dot products r^T P^-1 r and r^T r, and the search residual P^-1 r at
        the points ``send``, which other strips have in their halo.
        """
        self.r = np.array(b, dtype=float)
        self.n_solutions = self.r.shape[1]
        self.send = send
        if probes:
            g = np.random.default_rng(seed).integers(0, 2, (len(b), probes)) * 2.0 - 1.0
            for r0, r1, inverses in self.blocks:
                # P^-1 = C C^T, so S = C^-T is a square root of P: S S^T = P
                size = inverses.shape[1]
                for i, inverse in enumerate(inverses):
                    rows = slice(r0 + i * size, r0 + (i + 1) * size)
                    g[rows] = solve_triangular(np.linalg.cholesky(inverse), g[rows], lower=True, trans="T")
            self.r = np.hstack([self.r, g])
        self.solution = np.zeros((len(b), self.n_solutions))
        self.p, self.s = np.zeros_like(self.r), np.zeros_like(self.r)
        return self._residual()

    def _residual(self):
        self.u = self.precondition(self.r)
        return (np.einsum('ij,ij->j', self.r, self.u), np.einsum('ij,ij->j', self.r, self.r),
                self.u[self.send])

    def curvature(self, halo):
        """w = (K+V) u; returns the partial dot products u^T w."""
        self.w = self.product(self.u, halo)
        return np.einsum('ij,ij->j', self.u, self.w)

    def advance(self, alpha, beta):
        """One step along p = u + beta p; returns as :py:meth:`begin`.

        With fewer step lengths than columns the last columns, the probes, are finished and
        dropped. A step length of 0 leaves a column as it is.
        """
        k = len(alpha)
        if k < self.r.shape[1]:
            self.r, self.u, self.w = self.r[:, :k].copy(), self.u[:, :k], self.w[:, :k]
            self.p, self.s = self.p[:, :k].copy(), self.s[:, :k].copy()
        self.p *= beta
        self.p += self.u
        self.s *= beta
        self.s += self.w
        q = self.n_solutions
        self.solution += alpha[:q] * self.p[:, :q]
        self.r -= alpha * self.s
        return self._residual()

    def finish(self):
        """The solution at this strip's points; frees the CG vectors."""
        solution = self.solution
        self.solution = self.r = self.u = self.w = self.p = self.s = None
        return solution


##########################################################################
###################### client side #######################################
##########################################################################
class _LocalStrip:
    """A RowStrip in this process behind the actor interface: calls return futures."""

    class _Done:
        def __init__(self, value): self.value = value

        def result(self): return self.value

    def __init__(self, strip):
        self.strip = strip

    def __getattr__(self, name):
        method = getattr(self.strip, name)
        return lambda *args: self._Done(method(*args))


class StripCluster:
    """One :py:class:`RowStrip` per worker for one data set and kernel.

    ``client=None`` keeps the strips in this process, one per entry of ``weights``: the same
    algorithm without a cluster.

    Parameters
    ----------
    client : distributed.Client or None
    x : np.ndarray or list
        The points, in the user's order.
    kernel : callable
    k_n_params : int
        The kernel's arity, 3 or 4.
    batch_size : int
        ``gp2Scale_batch_size``: a strip is evaluated in ``batch_size x batch_size`` kernel calls,
        or ``batch_size x N`` with ``rowwise``.
    x_future : distributed.Future, optional
        ``x``, already scattered.
    weights : dict or list
        Threads per worker: ``{address: threads}``, or a list without a client.
    """

    def __init__(self, client, x, kernel, k_n_params, batch_size, rowwise, weights, x_future=None):
        self.client = client
        self.n = len(x)
        self.order = spatial_order(x)
        addresses = list(weights) if client is not None else [None] * len(weights)
        threads = [weights[a] for a in addresses] if client is not None else list(weights)
        self.strips = strip_boundaries(self.n, threads)
        self.addresses = addresses[:len(self.strips)]
        # keys of matrices nobody refers to any more; the workers drop them at the next assembly
        self.forgotten = []
        self.last_key = 0
        # (key, noise, block size, log|P|) of the matrix the workers have selected; no reference to
        # its _Strips, which would keep a matrix nobody uses alive
        self.selected = None
        self.futures = []
        if client is None:
            self.actors = [_LocalStrip(RowStrip(x, self.order, a, b, kernel, k_n_params, batch_size, rowwise, t))
                           for (a, b), t in zip(self.strips, threads)]
            return
        order = client.scatter(self.order, workers=self.addresses, broadcast=True, direct=True, hash=False)
        # one actor per worker, pinned: they work in lockstep, so two on one worker would wait for each other
        self.futures = [client.submit(RowStrip, x_future, order, a, b, kernel, k_n_params, batch_size, rowwise, t,
                                      actor=True, pure=False, workers=[address], allow_other_workers=False)
                        for (a, b), t, address in zip(self.strips, threads, self.addresses)]
        self.actors = [future.result() for future in self.futures]
        logger.debug("distributedCG: {} strips on {} threads", len(self.strips), sum(threads))

    def call(self, method, *args):
        """``method`` on every strip at the same time; each of ``args`` is a list, one entry per strip."""
        try:
            calls = [getattr(actor, method)(*(a[i] for a in args)) for i, actor in enumerate(self.actors)]
            return [c.result() for c in calls]
        except (OSError, RuntimeError) as e:
            # dask reports a lost actor as either; any other RuntimeError is the kernel's own
            if isinstance(e, RuntimeError) and "Worker holding Actor was lost" not in str(e): raise
            raise RuntimeError(
                f"linalg_mode={DISTRIBUTED_MODE!r}: a dask worker holding part of K was lost during {method!r} "
                f"({type(e).__name__}: {e}). Often it ran out of memory; use more workers, or a kernel with "
                f"a smaller support. Create the GP again to continue.") from e

    def same(self, value):
        """An argument that is the same for every strip."""
        return [value] * len(self.strips)

    def split(self, v):
        """A vector or matrix in the spatial order, cut into the strips' parts."""
        return [v[a:b] for a, b in self.strips]

    def covariance(self, hyperparameters, args):
        """Evaluate K on the workers and return its :py:class:`DistributedMatrix`."""
        st = time.time()
        self.last_key += 1
        forget, self.forgotten = self.forgotten, []
        parts = self.call("assemble", self.same(self.last_key), self.same(np.asarray(hyperparameters)),
                          self.same(args), self.same(forget))
        halos = [p[0] for p in parts]
        K = _Strips(self, self.last_key, halos, nnz=sum(p[1] for p in parts),
                    squared_norm=sum(p[2] for p in parts))
        diagonal = np.empty(self.n)
        diagonal[self.order] = np.concatenate([p[3] for p in parts])
        logger.debug("distributedCG: K assembled on the workers after {} seconds, sparsity {}, halo {} of {} points",
                     time.time() - st, K.nnz / self.n ** 2, sum(len(h) for h in halos), self.n)
        return DistributedMatrix(K, diagonal, np.zeros(self.n))


class _Strips:
    """The K stored under one key on the workers; when the last reference goes, so does K."""

    def __init__(self, cluster, key, halos, nnz, squared_norm):
        self.cluster, self.key, self.halos = cluster, key, halos
        self.nnz, self.squared_norm = nnz, squared_norm
        # what each strip has to send: its points that are in some other strip's halo
        wanted = np.unique(np.concatenate(halos))
        self.wanted = wanted
        self.send = [wanted[(wanted >= a) & (wanted < b)] - a for a, b in cluster.strips]
        self.receive = [np.searchsorted(wanted, halo) for halo in halos]

    def __del__(self):
        self.cluster.forgotten.append(self.key)

    def exchange(self, sent):
        """Turn what the strips sent, in strip order, into each strip's halo."""
        pool = np.concatenate(sent)
        return [pool[receive] for receive in self.receive]


class DistributedMatrix:
    """K + diag(noise), with K in strips on the workers. What ``GP.K`` is in this mode.

    It has a ``shape``, ``nnz`` and ``diagonal()`` like a sparse matrix, and :py:meth:`solve`.
    A pickled or copied one has lost the workers: it keeps its size, but cannot solve.
    """
    ndim = 2

    def __init__(self, strips, K_diagonal, noise):
        self._strips = strips
        self._K_diagonal, self.noise = K_diagonal, noise
        self.shape = (len(noise), len(noise))
        self.nnz = strips.nnz
        self._squared_norm = strips.squared_norm

    def __getstate__(self):
        return {**self.__dict__, "_strips": None}

    @property
    def strips(self):
        if self._strips is None:
            raise RuntimeError(f"This GP was copied or unpickled, and with linalg_mode={DISTRIBUTED_MODE!r} the "
                               f"covariance matrix stays on the dask workers. Create the GP again with a dask_client.")
        return self._strips

    def diagonal(self):
        return self._K_diagonal + self.noise

    def add_diagonal(self, noise):
        noise = np.asarray(noise, dtype=float)
        if noise.ndim != 1:
            raise ValueError(f"linalg_mode={DISTRIBUTED_MODE!r} needs the noise as a vector, one variance per point.")
        return DistributedMatrix(self.strips, self._K_diagonal, self.noise + noise)

    def fingerprint(self):
        """(shape, nnz, trace, Frobenius norm), as :py:meth:`fvgp.gp_kv.GPkv.matrix_fingerprint`."""
        diagonal = self.diagonal()
        squared = self._squared_norm + diagonal @ diagonal - self._K_diagonal @ self._K_diagonal
        return self.shape, self.nnz, float(diagonal.sum()), float(np.sqrt(squared))

    def tocsr(self):
        """The matrix collected on the client. For small problems: this is what the mode avoids."""
        strips, cluster = self.strips, self.strips.cluster
        parts = []
        for (data, indices, indptr), (a, b), halo in zip(cluster.call("rows", cluster.same(strips.key)),
                                                         cluster.strips, strips.halos):
            columns = np.concatenate([np.arange(a, b), halo])
            parts.append(sparse.csr_matrix((data, columns[indices], indptr), shape=(b - a, cluster.n)))
        inverse = np.argsort(cluster.order)
        return (sparse.vstack(parts, format="csr")[inverse][:, inverse] + sparse.diags(self.noise)).tocsr()

    def toarray(self):
        return self.tocsr().toarray()

    ################### the solve ###################
    def _select(self, block_size):
        """Make this the workers' current matrix, preconditioner included; returns log|P|."""
        cluster = self.strips.cluster
        selected = cluster.selected
        if selected is None or selected[0] != self.strips.key or selected[1] is not self.noise or \
                selected[2] != block_size:
            cluster.selected = None
            st = time.time()
            cluster.call("select", cluster.same(self.strips.key), cluster.split(self.noise[cluster.order]))
            try:
                logdet = sum(cluster.call("factor", cluster.same(block_size)))
            except np.linalg.LinAlgError as e:
                raise np.linalg.LinAlgError(
                    f"A diagonal block of K+V is not positive definite ({e}). Common causes: noise that is too "
                    f"small, (nearly) duplicate points, or a kernel that is not positive definite.") from e
            cluster.selected = (self.strips.key, self.noise, block_size, logdet)
            logger.debug("distributedCG: block Jacobi preconditioner built after {} seconds", time.time() - st)
        return cluster.selected[3]

    def _product(self, v):
        """(K+V) v for v in the spatial order, computed on the workers."""
        strips, cluster = self.strips, self.strips.cluster
        return np.concatenate(cluster.call("product", cluster.split(v), [v[halo] for halo in strips.halos]))

    def solve(self, b, x0=None, args=None):
        """(K+V)^-1 b. See :py:meth:`solve_and_logdet` for ``args``."""
        return self._solve(b, x0, args, logdet=False)[0]

    def solve_and_logdet(self, b, x0=None, args=None):
        """(K+V)^-1 b and log|K+V| from the same iterations.

        Parameters
        ----------
        b : np.ndarray
            Right-hand sides, (N) or (N x k).
        x0 : np.ndarray, optional
            Initial guess for the solution.
        args : dict, optional
            ``sparse_cg_tol`` (1e-5), relative residual of the solution; ``sparse_cg_maxiter``
            (5000); ``distributed_block_size`` (256), points per block of the preconditioner;
            ``distributed_logdet_tol`` (1e-2), relative residual at which a probe stops;
            ``distributed_rhs_block`` (64), right-hand sides per CG run; and
            ``random_logdet_error_rtol`` (0.01), ``random_logdet_error_atol``,
            ``random_logdet_min_num_samples`` (10), ``random_logdet_max_num_samples`` (5000) and
            ``random_logdet_seed`` (0) for the number of probes. The probes are the same in every
            evaluation, so the estimated likelihood is a smooth function of the hyperparameters.

        Return
        ------
        x : np.ndarray
            Shaped like ``b``.
        logdet : float
        info : dict
            ``variance`` of the log-determinant's estimate and ``num_samples_used``.
        """
        return self._solve(b, x0, args, logdet=True)

    def _solve(self, b, x0, args, logdet):
        args = args or {}
        st = time.time()
        cluster = self.strips.cluster
        order, shape = cluster.order, np.shape(b)
        b = np.asarray(b, dtype=float).reshape(len(b), -1)
        if x0 is not None:
            x0 = np.asarray(x0, dtype=float).reshape(len(x0), -1)
            if x0.shape != b.shape: x0 = None
        tol, maxiter = args.get("sparse_cg_tol", 1e-5), args.get("sparse_cg_maxiter", 5000)
        if maxiter is None: maxiter = 10 * len(b)
        logdet_P = self._select(int(args.get("distributed_block_size", 256)))
        minimum = int(args.get("random_logdet_min_num_samples", 10)) if logdet else 0

        samples = np.empty(0)
        x = np.empty_like(b)
        width = max(1, int(args.get("distributed_rhs_block", 64)))
        iterations = 0
        for start in range(0, b.shape[1], width):
            columns = slice(start, start + width)
            guess = None if x0 is None else x0[order, columns]
            solution, quadratures, steps = self._run(b[order, columns], guess, tol, maxiter, args,
                                                     probes=minimum if start == 0 else 0)
            x[order, columns] = solution
            iterations += steps
            if start == 0: samples = quadratures
        if not logdet:
            logger.debug("distributedCG solve: {} columns, {} iterations, {} seconds",
                         b.shape[1], iterations, time.time() - st)
            return x.reshape(shape), None, None

        maximum = max(minimum, int(args.get("random_logdet_max_num_samples", 5000)))
        atol, rtol = args.get("random_logdet_error_atol"), args.get("random_logdet_error_rtol")
        if atol is None and rtol is None: rtol = 0.01
        while True:
            estimate = logdet_P + samples.mean()
            variance = float(np.var(samples, ddof=1) / len(samples)) if len(samples) > 1 else None
            target = max(atol or 0.0, (rtol or 0.0) * abs(estimate))
            # 1.96 standard errors: a 95% interval, as imate's
            if variance is None or 1.96 * np.sqrt(variance) <= target or len(samples) >= maximum: break
            needed = maximum if target == 0.0 else 1.1 * len(samples) * 1.96 ** 2 * variance / target ** 2
            more = int(np.ceil(min(needed, maximum))) - len(samples)
            quadratures = self._run(np.empty((len(b), 0)), None, tol, maxiter, args,
                                    probes=min(max(more, 1), width), batch=len(samples))[1]
            samples = np.concatenate([samples, quadratures])
        logger.debug("distributedCG solve and logdet: {} iterations, {} probes, {} seconds",
                     iterations, len(samples), time.time() - st)
        return x.reshape(shape), float(estimate), {"variance": variance, "num_samples_used": len(samples)}

    def _run(self, b, x0, tol, maxiter, args, probes, batch=0):
        """One CG run, restarted while the true residual misses the tolerance.

        Everything is in the spatial order. Returns the solution, the probes' estimates of
        tr log(S^-1 (K+V) S^-T) and the number of iterations.
        """
        scale = np.linalg.norm(b, axis=0)
        target = tol * scale   # relative to b: a warm start may leave the residual anywhere
        x = np.zeros_like(b) if x0 is None else np.where(scale > 0, x0, 0.0)
        r = b if x0 is None else b - self._product(x)
        dx, samples, iterations = self._iterate(r, target, maxiter, args, probes, batch)
        x = x + dx
        if b.shape[1] == 0: return x, samples, iterations
        r = b - self._product(x)
        residual = np.linalg.norm(r, axis=0)
        # CG stops on its recursive residual; allow the true one a little rounding
        for _ in range(3):
            if np.all(residual <= 1.5 * target) or iterations >= maxiter: break
            logger.debug("distributedCG restarted: relative residual {}", np.max(residual / np.maximum(scale, 1e-300)))
            dx, _, steps = self._iterate(r, target, maxiter - iterations, args, 0, 0)
            r = b - self._product(x + dx)
            new_residual = np.linalg.norm(r, axis=0)
            iterations += steps
            # as accurate as rounding allows (a NaN counts as no better)
            if not np.max(new_residual / np.maximum(target, 1e-300)) < np.max(residual / np.maximum(target, 1e-300)):
                break
            x, residual = x + dx, new_residual
        if np.any(residual > 1.5 * target):
            warnings.warn(f"distributedCG did not reach the tolerance in {iterations} iterations: relative residual "
                          f"{np.max(residual / np.maximum(scale, 1e-300)):.1e} instead of {tol:.1e}. More noise, "
                          f"a larger args['distributed_block_size'] or args['sparse_cg_maxiter'] can help.")
        return x, samples, iterations

    def _iterate(self, r, target, maxiter, args, probes, batch):
        """CG from x = 0 until ||r|| <= target in the first columns and the probes have stopped."""
        strips, cluster = self.strips, self.strips.cluster
        q = r.shape[1]
        seed = int(args.get("random_logdet_seed", 0))
        seeds = [(seed, batch, i) for i in range(len(cluster.strips))]
        out = cluster.call("begin", cluster.split(r), strips.send, cluster.same(probes), seeds)
        gamma, rr = sum(o[0] for o in out), sum(o[1] for o in out)
        target = np.maximum(target, 1e-15 * np.sqrt(rr[:q]))   # nothing below rounding
        probe_target = args.get("distributed_logdet_tol", 1e-2) ** 2 * gamma[q:]
        alphas, betas = [], []
        alpha, gamma_old = np.ones(q + probes), np.full(q + probes, np.inf)
        running = np.concatenate([rr[:q] > target ** 2, np.ones(probes, dtype=bool)])
        steps = np.zeros(probes, dtype=int)
        iteration = 0
        while running.any() and iteration < maxiter:
            k = len(gamma)
            delta = sum(cluster.call("curvature", strips.exchange([o[2] for o in out])))
            beta = np.divide(gamma, gamma_old, out=np.zeros(k), where=running)
            curvature = delta - beta * gamma / alpha
            # A probe stops far above rounding, so there p^T (K+V) p <= 0 is a property of the matrix.
            # A solution column may just have reached rounding: it stays where it is.
            if np.any(running[q:] & ~(curvature[q:] > 0)):
                raise np.linalg.LinAlgError("K+V is not positive definite. Common causes: a kernel that is not "
                                            "positive definite, or noise that is too small.")
            running &= curvature > 0
            step = np.divide(gamma, curvature, out=np.zeros(k), where=running)
            beta = np.where(running, beta, 0.0)
            alphas.append(step[q:])
            betas.append(beta[q:])
            steps[:k - q] += running[q:]
            iteration += 1
            if k > q and not running[q:].any(): k = q
            out = cluster.call("advance", cluster.same(step[:k]), cluster.same(beta[:k]))
            gamma_old, alpha = gamma[:k], np.where(running, step, 1.0)[:k]
            gamma, rr = sum(o[0] for o in out), sum(o[1] for o in out)
            running = running[:k]
            running[:q] &= rr[:q] > target ** 2
            running[q:] &= gamma[q:] > probe_target[:k - q]
        samples = np.array([_quadrature([a[j] for a in alphas[:steps[j]]], [b[j] for b in betas[:steps[j]]], cluster.n)
                            for j in range(probes)])
        return np.concatenate(cluster.call("finish")), samples, iteration


def _quadrature(alpha, beta, n):
    """g^T log(M) g for ||g||^2 = n from the CG step lengths of a run on M started at g.

    CG and Lanczos are the same process: T has 1/alpha_j + beta_j/alpha_{j-1} on its diagonal
    and sqrt(beta_{j+1})/alpha_j next to it (beta_0 = 0), and g^T f(M) g is approximately
    n e_1^T f(T) e_1.
    """
    alpha, beta = np.array(alpha), np.array(beta)
    diagonal = 1.0 / alpha
    diagonal[1:] += beta[1:] / alpha[:-1]
    eigenvalues, vectors = lanczos_eigh(diagonal, np.sqrt(beta[1:]) / alpha[:-1])
    return n * float(vectors[0] ** 2 @ np.log(np.maximum(eigenvalues, 1e-300)))
