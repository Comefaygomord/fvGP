"""A Gaussian process for millions of points in two dimensions.

The field lives on a grid and is a Gaussian Markov random field there. Three facts make it fast:

1. **The Matern kernel with nu = 1 is Markovian in 2-D.** It is the covariance of the solution of
   (1 - a_x d^2/dx^2 - a_y d^2/dy^2) u = white noise, with a = lengthscale^2 / 2 (Whittle 1954; Lindgren,
   Rue and Lindstrom 2011). Discretized with finite elements, its *precision* matrix Q is sparse: a node
   only meets the 12 nodes within two steps.
2. **The data enter through sums.** With y = A u + noise, A the bilinear interpolation from the nodes, the
   posterior precision is P = Q + A^T V^-1 A. A^T V^-1 A, A^T V^-1 y and y^T V^-1 y are computed once, in
   O(n); no later likelihood, gradient or prediction touches the data again.
3. **P is factored by nested dissection** (George 1973): O(M^1.5) operations for M nodes, exactly, whatever
   the hyperparameters and however uneven the data. On a grid all pieces of one level have the same shape,
   so a level is one batch of small dense matrices (:py:class:`_Dissection`).

The likelihood follows from the determinant lemma and the Woodbury identity,

    log|K + V| = log|P| - log|Q| + log|V|,    r^T (K+V)^-1 r = r^T V^-1 r - b^T P^-1 b,   b = A^T V^-1 r,

and its gradient, like all posterior variances, from the entries of P^-1 at the nonzeros of P, which a pass
back through the factor delivers (Takahashi's selected inversion).

The one approximation is the grid: detail finer than its spacing is not represented. In training it looks like
noise; in predictions its variance is added. :py:meth:`GridGP.grid_error` gives its size;
dev/million_points_2d.md has the measurements.
"""
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from loguru import logger
from scipy.linalg import eigh_tridiagonal, lapack
from scipy.optimize import minimize
from scipy.special import k1
from threadpoolctl import threadpool_limits

# Neighbors of a node in Q (and, with a minus sign, the other half): (steps in x, steps in y).
_OFFSETS = ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2))
_LEAF = 10                      # pieces of at most _LEAF x _LEAF nodes are not cut further
_TILE = 192                     # large dense matrices are worked on in tiles of this size
_GROWTH = 1.4                   # growth of the spacing in the padding around the data
GRID_MIN_POINTS = 5000          # above this many points in 2-D, choose_gp takes GridGP (dev/million_points_2d.md)
_PAD_LENGTHSCALES = 3.0         # width of the padding, in units of the largest length scale


def _threads():
    try:
        return max(1, int(os.environ["OMP_NUM_THREADS"]))
    except (KeyError, ValueError):
        return os.cpu_count() or 1


def grid_sizes(largest=1100):
    """The numbers of nodes per axis that can be halved, by separators two nodes wide, down to leaves."""
    return sorted({(a + 2) * 2 ** k - 2 for a in range(6, 10) for k in range(0, 12)
                   if 30 <= (a + 2) * 2 ** k - 2 <= largest})


class _Class:
    """The pieces of one level that touch the same sides of the grid: they have the same matrix structure."""

    def __init__(self, members, sep, halo):
        self.members = members          # their numbers within the level
        self.sep = sep                  # (pieces, s) nodes eliminated here
        self.halo = halo                # (pieces, b) later nodes they are coupled to
        self.children = []              # (level class, positions in it, positions of its halo in our front)
        self.s, self.b = sep.shape[1], halo.shape[1]


class _Dissection:
    """
    Cholesky factorization of a symmetric matrix with the stencil ``_OFFSETS`` on an N x N grid.

    Two rows of nodes cut the grid into halves that do not touch, each half is cut again, and so on. The
    nodes are eliminated from the smallest pieces up; eliminating a piece's own nodes ("sep") leaves a dense
    Schur complement on the nodes around it ("halo"), which is added into the piece it was cut from.
    """

    def __init__(self, N):
        self.N = N
        self.levels = self._cut()
        self.threads = _threads()
        self.pool = ThreadPoolExecutor(self.threads)

    # ---- structure ---------------------------------------------------------------------------------------
    def _cut(self):
        N = self.N
        origins, shape = np.zeros((1, 2), dtype=np.int64), (N, N)
        levels, previous = [], None
        while True:
            leaf = max(shape) <= _LEAF
            axis = int(shape[1] > shape[0])
            half = (shape[axis] - 2) // 2
            if leaf:
                sep = np.indices(shape).reshape(2, -1).T
            else:
                sep = np.indices((2, shape[1 - axis])).reshape(2, -1).T[:, ::1 if axis == 0 else -1]
                sep = sep + (np.array([half, 0]) if axis == 0 else np.array([0, half]))
            i, j = np.indices((shape[0] + 4, shape[1] + 4)).reshape(2, -1) - 2
            di = np.maximum(np.maximum(-i, i - shape[0] + 1), 0)
            dj = np.maximum(np.maximum(-j, j - shape[1] + 1), 0)
            around = (di + dj > 0) & (di + dj <= 2)
            halo = np.stack([i[around], j[around]], axis=1)

            touches = np.stack([origins[:, 0] > 0, origins[:, 0] + shape[0] < N,
                                origins[:, 1] > 0, origins[:, 1] + shape[1] < N], axis=1)
            code = touches @ np.array([1, 2, 4, 8])
            classes = []
            place = np.empty((len(origins), 2), dtype=np.int64)
            for c in np.unique(code):
                members = np.flatnonzero(code == c)
                o = origins[members]
                h = halo + o[0]
                h = halo[np.all((h >= 0) & (h < N), axis=1)]
                flat = np.array([N, 1])
                place[members, 0] = len(classes)
                place[members, 1] = np.arange(len(members))
                classes.append(_Class(members, (o @ flat)[:, None] + sep @ flat, (o @ flat)[:, None] + h @ flat))
                self._stencil_positions(classes[-1])
            if previous is not None: self._link(previous, classes, place)
            levels.append(classes)
            previous = classes
            if leaf: return levels[::-1]
            step = np.array([half + 2, 0]) if axis == 0 else np.array([0, half + 2])
            origins = np.stack([origins, origins + step], axis=1).reshape(-1, 2)
            shape = (half, shape[1]) if axis == 0 else (shape[0], half)

    def _stencil_positions(self, c):
        """Where the matrix entries whose first node is eliminated here sit in the front of the class."""
        N = self.N
        front = np.concatenate([c.sep[0], c.halo[0]])
        order = np.argsort(front)
        c.entries = []
        for k, (di, dj) in enumerate(_OFFSETS):
            i, j = front // N, front % N
            inside = (i + di < N) & (j + dj < N) & (j + dj >= 0)
            row = np.flatnonzero(inside)
            other = front[row] + di * N + dj
            at = np.minimum(np.searchsorted(front, other, sorter=order), len(front) - 1)
            col = order[at]
            keep = (front[col] == other) & ((row < c.s) | (col < c.s))
            row, col = row[keep], col[keep]
            # nodes of the entry in every piece: the first node's place, by its shift from the first sep node
            c.entries.append((k, row, col, front[row] - c.sep[0, 0]))

    @staticmethod
    def _link(parents, children, place):
        for p in parents:
            front = np.concatenate([p.sep[0], p.halo[0]])
            order = np.argsort(front)
            for side in (0, 1):
                numbers = 2 * p.members + side
                which = place[numbers[0], 0]
                assert np.all(place[numbers, 0] == which)
                child, at = children[which], place[numbers, 1]
                p.children.append((which, at, order[np.searchsorted(front, child.halo[at[0]], sorter=order)]))

    # ---- numbers -----------------------------------------------------------------------------------------
    def run_level(self, classes, work):
        """
        Call ``work(position of the class, slice of its pieces, threaded)`` for all pieces of a level: many small
        pieces in parallel, or a few large ones in turn, each then using the threads itself (``threaded``).
        """
        pieces = sum(len(c.members) for c in classes)
        largest = max(c.s + c.b for c in classes)
        if largest > _TILE and pieces < 4 * self.threads:
            for position, c in enumerate(classes):
                for i in range(len(c.members)): work(position, slice(i, i + 1), True)
            return
        tasks = []
        for position, c in enumerate(classes):
            size = max(1, min(-(-len(c.members) // self.threads), int(2e6) // (c.s + c.b) ** 2))
            tasks += [(position, slice(i, i + size), False) for i in range(0, len(c.members), size)]
        self.map(lambda task: work(*task), tasks)

    def map(self, work, tasks):
        if self.threads == 1 or len(tasks) == 1:
            for task in tasks: work(task)
        else: list(self.pool.map(work, tasks))

    def tiles(self, start, stop):
        return [slice(i, min(i + _TILE, stop)) for i in range(start, stop, _TILE)]

    def product(self, A, B, out):
        """out = A B, by blocks of columns."""
        def one(J): out[:, J] = A @ B[:, J]
        self.map(one, self.tiles(0, B.shape[1]))
        return out

    def add_into(self, F, into, S):
        """F[into, into] += S, by blocks of rows."""
        def one(I): F[into[I][:, None], into] += S[I]
        self.map(one, self.tiles(0, len(into)))

    def factor(self, stencil):
        """Factor the matrix with the entries ``stencil[k][node]`` = A[node, node + _OFFSETS[k]]."""
        return _Factor(self, stencil)


class _Factor:
    """For every class of pieces: Li, the inverse Cholesky factor of the sep block, and X = Li F_sep,halo."""

    def __init__(self, structure, stencil):
        self.structure = structure
        self.parts = []                             # (class, Li, X), from the smallest pieces up
        self.logdet = 0.0
        S = []
        with threadpool_limits(limits=1, user_api="blas"):
            for classes in structure.levels:
                below = S
                sizes = [(len(c.members), c.s, c.b) for c in classes]
                Li, X = [np.empty((B, s, s)) for B, s, b in sizes], [np.empty((B, s, b)) for B, s, b in sizes]
                S, logdets = [np.empty((B, b, b)) for B, s, b in sizes], [np.empty(B) for B, s, b in sizes]

                def work(at, part, threaded, classes=classes, below=below, Li=Li, X=X, S=S, logdets=logdets):
                    c = classes[at]
                    s, nodes = c.s, c.sep[part, 0][:, None]
                    F = np.zeros((len(nodes), s + c.b, s + c.b))
                    for k, row, col, shift in c.entries:
                        F[:, row, col] = F[:, col, row] = stencil[k][nodes + shift]
                    if threaded:
                        for which, child, into in c.children:
                            structure.add_into(F[0], into, below[which][child[part.start]])
                        logdets[at][part] = self._eliminate(F[0], s, Li[at][part.start], X[at][part.start],
                                                            S[at][part.start])
                        return
                    for which, child, into in c.children:
                        F[:, into[:, None], into] += below[which][child[part]]
                    L = np.linalg.cholesky(F[:, :s, :s])
                    logdets[at][part] = 2.0 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
                    inverse = np.linalg.inv(L) if s < 48 else np.stack([lapack.dtrtri(one, lower=1)[0] for one in L])
                    Li[at][part] = inverse
                    x = X[at][part] = inverse @ F[:, :s, s:]
                    for piece, front, xi in zip(range(len(nodes)), F, x):
                        S[at][part.start + piece] = front[s:, s:] - xi.T @ xi

                structure.run_level(classes, work)
                self.logdet += sum(float(d.sum()) for d in logdets)
                self.parts += zip(classes, Li, X)

    def _eliminate(self, F, s, Li, X, S):
        """Blocked elimination of the first s rows of one large front, on all threads. Returns the log-determinant."""
        structure, size = self.structure, F.shape[0]
        for K in structure.tiles(0, s):
            L = np.linalg.cholesky(F[K, K])
            inverse = lapack.dtrtri(L, lower=1)[0]
            F[K, K] = L.T
            rest = structure.tiles(K.stop, s) + structure.tiles(s, size)

            def panel(J, K=K, inverse=inverse): F[K, J] = inverse @ F[K, J]

            def update(IJ, K=K):
                I, J = IJ
                F[I, J] -= F[K, I].T @ F[K, J]

            structure.map(panel, rest)
            structure.map(update, [(I, J) for J in rest for I in rest if I.start <= J.start])
        U = np.triu(F[:s, :s])
        Li[:] = lapack.dtrtri(U, lower=0)[0].T
        X[:] = F[:s, s:]

        def mirror(I):
            S[I, I.start:] = F[s + I.start:s + I.stop, s + I.start:]
            S[I.stop:, I] = S[I, I.stop:].T

        structure.map(mirror, structure.tiles(0, size - s))
        return 2.0 * np.log(np.diagonal(U)).sum()

    def solve(self, b):
        """A^-1 b for b of shape (nodes, k)."""
        x = np.array(b, dtype=float)
        with threadpool_limits(limits=1, user_api="blas"):
            for c, Li, X in self.parts:
                z = x[c.sep] = Li @ x[c.sep]
                if c.b: np.subtract.at(x, c.halo, X.transpose(0, 2, 1) @ z)
            for c, Li, X in reversed(self.parts):
                z = x[c.sep]
                if c.b: z = z - X @ x[c.halo]
                x[c.sep] = Li.transpose(0, 2, 1) @ z
        return x

    def inverse_stencil(self):
        """The entries of A^-1 at the nonzeros of A, in the form of ``stencil``."""
        structure, levels = self.structure, self.structure.levels
        out = np.zeros((len(_OFFSETS), structure.N ** 2))
        end = len(self.parts)
        halo = [np.empty((1, 0, 0))]                # per class of the level: A^-1 on the halos of its pieces
        with threadpool_limits(limits=1, user_api="blas"):
            for number in range(len(levels) - 1, -1, -1):
                parts = self.parts[end - len(levels[number]):end]
                end -= len(parts)
                below = [np.empty((len(d.members), d.b, d.b)) for d in levels[number - 1]] if number else []

                def work(at, part, threaded, parts=parts, halo=halo, below=below):
                    c, Li, X = parts[at]
                    Z = self._front_inverse(Li[part.start], X[part.start], halo[at][part.start])[None] if threaded \
                        else self._front_inverses(Li[part], X[part], halo[at][part])
                    nodes = c.sep[part, 0][:, None]
                    for k, row, col, shift in c.entries: out[k][nodes + shift] = Z[:, row, col]
                    for which, child, into in c.children: below[which][child[part]] = Z[:, into[:, None], into]

                structure.run_level(levels[number], work)
                halo = below
        return out

    @staticmethod
    def _front_inverses(Li, X, Zbb):
        """A^-1 on sep and halo from A^-1 on the halo, for a batch of pieces."""
        s, b = X.shape[1:]
        T = Li.transpose(0, 2, 1)
        G = T @ X
        GZ = G @ Zbb
        Z = np.empty((len(X), s + b, s + b))
        Z[:, :s, :s] = T @ Li + GZ @ G.transpose(0, 2, 1)
        Z[:, :s, s:] = -GZ
        Z[:, s:, :s] = -GZ.transpose(0, 2, 1)
        Z[:, s:, s:] = Zbb
        return Z

    def _front_inverse(self, Li, X, Zbb):
        """The same for one large piece, on all threads."""
        product, (s, b) = self.structure.product, X.shape
        Z = np.empty((s + b, s + b))
        product(Li.T, Li, Z[:s, :s])
        if b:
            G = product(Li.T, X, np.empty((s, b)))
            GZ = product(G, Zbb, np.empty((s, b)))
            Z[:s, :s] += product(GZ, G.T, np.empty((s, s)))
            Z[:s, s:] = -GZ
            Z[s:, :s] = Z[:s, s:].T
            Z[s:, s:] = Zbb
        return Z


_STRUCTURES = {}


def _structure(N):
    if N not in _STRUCTURES: _STRUCTURES[N] = _Dissection(N)
    return _STRUCTURES[N]


def _shifted(a, di, dj):
    """b[i, j] = a[i + di, j + dj], zero outside."""
    N, out = a.shape[0], np.zeros_like(a)
    i0, i1, j0, j1 = max(0, -di), N - max(0, di), max(0, -dj), N - max(0, dj)
    out[i0:i1, j0:j1] = a[i0 + di:i1 + di, j0 + dj:j1 + dj]
    return out


def _five_point_product(A, B, c):
    """The stencil of (A C^-1 B + B C^-1 A) / 2 for symmetric five-point matrices (diagonal, +x, +y)."""
    def one(A, B):
        d, x, y = (a / c for a in A)
        D, X, Y = B
        return [d * D + _shifted(x * X, -1, 0) + _shifted(1 / c, 1, 0) * A[1] * X
                + _shifted(y * Y, 0, -1) + _shifted(1 / c, 0, 1) * A[2] * Y,
                d * X + A[1] * _shifted(D / c, 1, 0),
                d * Y + A[2] * _shifted(D / c, 0, 1),
                A[1] * _shifted(Y / c, 1, 0) + A[2] * _shifted(X / c, 0, 1),
                A[1] * _shifted(1 / c, 1, 0) * _shifted(Y, 1, -1) + _shifted(y * X, 0, -1),
                A[1] * _shifted(X / c, 1, 0),
                A[2] * _shifted(Y / c, 0, 1)]
    return np.stack([(p + q) / 2 for p, q in zip(one(A, B), one(B, A))]).reshape(len(_OFFSETS), -1)


class _Grid:
    """N nodes per axis, evenly spaced over the data (with one spare cell) and ever wider apart around them."""

    def __init__(self, N, lower, upper, largest_lengthscale):
        self.N, self.lower, self.upper = N, lower, upper
        self.nodes, self.pad, self.spacing = [], [], []
        for d in range(2):
            pad = 2
            while True:
                h = (upper[d] - lower[d]) / (N - 3 - 2 * pad)
                steps = h * _GROWTH ** np.arange(1, pad + 1)
                if steps.sum() >= _PAD_LENGTHSCALES * largest_lengthscale[d] or 2 * pad + 13 > N // 2: break
                pad += 1
            outside = np.cumsum(steps)
            start, stop = lower[d] - h, upper[d] + h
            self.nodes.append(np.concatenate([(start - outside)[::-1], np.linspace(start, stop, N - 2 * pad),
                                              stop + outside]))
            self.pad.append(pad)
            self.spacing.append(h)
        # lumped finite elements in each axis: masses C, stiffness G = (diagonal, coupling to the next node)
        self.mass, self.stiffness, self.modes = [], [], []
        for x in self.nodes:
            h = np.diff(x)
            mass = 0.5 * (np.append(h, 0.0) + np.append(0.0, h))
            diagonal = np.append(1 / h, 0.0) + np.append(0.0, 1 / h)
            self.mass.append(mass)
            self.stiffness.append((diagonal, np.append(-1 / h, 0.0)))
            self.modes.append(np.maximum(eigh_tridiagonal(
                diagonal / mass, -1 / h / np.sqrt(mass[1:] * mass[:-1]), eigvals_only=True), 0.0))
        self.c = np.outer(*self.mass)
        zero = np.zeros_like(self.c)
        (gx, ex), (gy, ey) = self.stiffness
        self.mass_matrix = (self.c, zero, zero)
        self.gx = (np.outer(gx, self.mass[1]), np.outer(ex, self.mass[1]), zero)
        self.gy = (np.outer(self.mass[0], gy), zero, np.outer(self.mass[0], ey))
        self.log_c = np.log(self.c).sum()

    def locate(self, x):
        """The lower left node of the cell of every point, and the interpolation weights of its 4 corners."""
        cells, right = [], []
        for d in range(2):
            i = np.clip(np.searchsorted(self.nodes[d], x[:, d], side="right") - 1, 0, self.N - 2)
            left = self.nodes[d][i]
            cells.append(i)
            right.append((x[:, d] - left) / (self.nodes[d][i + 1] - left))
        node = cells[0] * self.N + cells[1]
        p, q = right
        return node, ((1 - p) * (1 - q), (1 - p) * q, p * (1 - q), p * q)

    def corners(self):
        return 0, 1, self.N, self.N + 1

    def pairs(self):
        """The 10 pairs of corners of a cell: (corner, corner, stencil entry, shift of its first node)."""
        N = self.N
        return ((0, 0, 0, 0), (1, 1, 0, 1), (2, 2, 0, N), (3, 3, 0, N + 1), (0, 2, 1, 0), (1, 3, 1, 1),
                (0, 1, 2, 0), (2, 3, 2, N), (0, 3, 3, 0), (1, 2, 4, 1))


class _Sums:
    """A^T W A, A^T W y, A^T W 1 and the scalar sums: all a likelihood needs of the data."""

    def __init__(self, grid):
        M = grid.N ** 2
        self.grid = grid
        self.AWA, self.AWy, self.AW1 = np.zeros((len(_OFFSETS), M)), np.zeros(M), np.zeros(M)
        self.yWy = self.yW1 = self.W1 = self.log_w = 0.0
        self.n = 0

    def add(self, x, y, w):
        grid, M = self.grid, self.grid.N ** 2
        for start in range(0, len(y), 1000000):
            part = slice(start, start + 1000000)
            yp, wp = y[part], w[part]
            node, a = grid.locate(x[part])
            wa = [wp * ak for ak in a]
            for k, shift in enumerate(grid.corners()):
                self.AWy += np.bincount(node + shift, wa[k] * yp, M)
                self.AW1 += np.bincount(node + shift, wa[k], M)
            for k, l, entry, shift in grid.pairs():
                self.AWA[entry] += np.bincount(node + shift, wa[k] * a[l], M)
            self.yWy += float(np.sum(wp * yp * yp))
            self.yW1 += float(np.sum(wp * yp))
            self.W1 += float(np.sum(wp))
            self.log_w += float(np.sum(np.log(wp)))
        self.n += len(y)


def _dot(A, B):
    """trace(A B) for two symmetric matrices given as stencils."""
    return float(np.sum(A[0] * B[0]) + 2.0 * np.sum(A[1:] * B[1:]))


class GridGP:
    """
    Gaussian process regression for very many points in two dimensions, on an ordinary computer.

    The kernel is the anisotropic Matern kernel with nu = 1,

        k(x, x') = s^2 r K_1(r),   r = sqrt(2) |(x - x') / l|,

    whose smoothness lies between the exponential kernel (1/2) and fvGP's default (3/2); K_1 is a modified
    Bessel function. The prior mean is the average of ``y_data``. Reading n points costs O(n) once; after
    that a likelihood with its gradient, or a set of predictions, costs O(nodes^3) for ``nodes`` nodes per axis,
    whatever n is.

    The noise must not be smaller than ``grid_error()``, the detail the grid misses. A trained noise variance
    takes care of that by itself; known ``noise_variances`` do not, and then ``train`` warns.

    Parameters
    ----------
    x_data : np.ndarray
        Input positions of shape (n, 2).
    y_data : np.ndarray
        Observations of shape (n) or (n, 1).
    init_hyperparameters : np.ndarray, optional
        [s^2, l_x, l_y, noise variance]; without the last one if ``noise_variances`` is given.
        The default is a rough guess from the data, meant to be trained.
    noise_variances : np.ndarray, optional
        Known noise variances of shape (n). By default, one variance is a hyperparameter.
    nodes : int, optional
        Nodes per axis of the finest grid; rounded up to one of ``grid_sizes()``. The default is 510. The
        largest, 1022, takes about 8 times as long and 4 times the memory.
    domain : np.ndarray, optional
        [[x_min, x_max], [y_min, y_max]], where the grid is fine. The default is the box around ``x_data``.
        Give it if later data, or predictions that matter, fall outside that box.

    Attributes
    ----------
    hyperparameters : np.ndarray
    """

    def __init__(self, x_data, y_data, init_hyperparameters=None, noise_variances=None, nodes=510, domain=None):
        self.x_data, self.y_data, self._w = self._check(x_data, y_data, noise_variances)
        self.noise_known = noise_variances is not None
        sizes = grid_sizes()
        if not 30 <= nodes <= sizes[-1]: raise ValueError(f"nodes must be between 30 and {sizes[-1]}.")
        self.nodes = next(size for size in sizes if size >= nodes)
        box = np.stack([self.x_data.min(axis=0), self.x_data.max(axis=0)], axis=1) if domain is None \
            else np.array(domain, dtype=float)
        if box.shape != (2, 2) or not np.all(box[:, 1] > box[:, 0]):
            raise ValueError("The domain must have a positive width in both dimensions.")
        self.domain = box
        self._sums = {}
        width = box[:, 1] - box[:, 0]
        variance = max(float(np.var(self.y_data)), 1e-12)
        guess = [variance, 0.2 * width[0], 0.2 * width[1]] + ([] if self.noise_known else [0.1 * variance])
        self._state = None
        self.set_hyperparameters(guess if init_hyperparameters is None else init_hyperparameters)

    @staticmethod
    def _check(x, y, noise_variances):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2: raise ValueError("GridGP needs x_data of shape (n, 2).")
        if y.shape not in ((len(x),), (len(x), 1)) or len(x) == 0:
            raise ValueError("y_data must have shape (n) or (n, 1), one value per point.")
        w = np.ones(len(x))
        if noise_variances is not None:
            v = np.asarray(noise_variances, dtype=float)
            if v.shape != (len(x),) or not np.all(v > 0):
                raise ValueError("noise_variances must be n positive numbers.")
            w = 1.0 / v
        y = y.reshape(-1)
        if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(w).all()):
            raise ValueError("The data contain NaN or infinity.")
        return x, y, w

    # ---- hyperparameters ---------------------------------------------------------------------------------
    def set_hyperparameters(self, hps):
        """Use these hyperparameters from now on."""
        hps = np.array(hps, dtype=float)
        if hps.shape != (3 if self.noise_known else 4,) or not np.all(hps > 0):
            raise ValueError("The hyperparameters are [s^2, l_x, l_y] and, unless noise_variances were given, "
                             "the noise variance; all positive.")
        self.hyperparameters = hps
        self._state = None

    def get_hyperparameters(self):
        return self.hyperparameters.copy()

    def get_hyperparameter_bounds(self):
        """The bounds ``train`` uses by default."""
        width = self.domain[:, 1] - self.domain[:, 0]
        variance = max(float(np.var(self.y_data)), 1e-12)
        bounds = [[1e-3 * variance, 1e3 * variance]] + [[2.0 * w / self.nodes, 2.0 * w] for w in width]
        return np.array(bounds + ([] if self.noise_known else [[1e-8 * variance, 10.0 * variance]]))

    # ---- likelihood --------------------------------------------------------------------------------------
    def _data(self, nodes):
        if nodes not in self._sums:
            width = self.domain[:, 1] - self.domain[:, 0]
            sums = _Sums(_Grid(nodes, self.domain[:, 0], self.domain[:, 1], 2.0 * width))
            sums.add(self.x_data, self.y_data, self._w)
            self._sums[nodes] = sums
        return self._sums[nodes]

    def _evaluate(self, hps, nodes, gradient=False):
        """Factor the posterior precision and solve for the posterior mean on the nodes."""
        sums = self._data(nodes)
        grid = sums.grid
        s2, ax, ay = hps[0], hps[1] ** 2 / 2, hps[2] ** 2 / 2
        noise = 1.0 if self.noise_known else hps[3]
        scale = s2 * 4 * np.pi * np.sqrt(ax * ay)
        K = [c + ax * gx + ay * gy for c, gx, gy in zip(grid.mass_matrix, grid.gx, grid.gy)]
        Q = _five_point_product(K, K, grid.c) / scale
        factor = _structure(nodes).factor(Q + sums.AWA / noise)
        mean = sums.yW1 / sums.W1
        b = (sums.AWy - mean * sums.AW1) / noise
        u = factor.solve(b[:, None])[:, 0]
        M = grid.N ** 2
        eigenvalues = 1 + ax * grid.modes[0][:, None] + ay * grid.modes[1][None, :]
        logdet_Q = grid.log_c + 2 * np.log(eigenvalues).sum() - M * np.log(scale)
        rVr = (sums.yWy - mean * sums.yW1) / noise
        logdet = factor.logdet - logdet_Q + sums.n * np.log(noise) - sums.log_w
        state = {"grid": grid, "factor": factor, "u": u, "mean": mean, "scale": scale, "hps": np.array(hps),
                 "log likelihood": -0.5 * (rVr - b @ u + logdet + sums.n * np.log(2 * np.pi))}
        if not gradient: return state

        Z = state["Z"] = factor.inverse_stencil()
        U = self._outer(u, grid.N)
        ZU = Z + U                                  # E[u u^T] given the data
        both = _dot(ZU, Q)
        dQ = [2 * _five_point_product([a * g for g in G], K, grid.c) / scale
              for a, G in ((ax, grid.gx), (ay, grid.gy))]
        dlog = [2 * a * float(np.sum(m / eigenvalues))
                for a, m in ((ax, grid.modes[0][:, None]), (ay, grid.modes[1][None, :]))]
        # d/dlog of: log|Q| / 2 - trace(Q E[u u^T]) / 2 - E|y - A u|^2 / (2 noise) - n log(noise) / 2
        slopes = [0.5 * (both - M)] + [(dlog[d] - 0.5 * M) - (_dot(ZU, dQ[d]) - 0.5 * both) for d in range(2)]
        if not self.noise_known:
            residual = rVr - 2 * b @ u + _dot(ZU, sums.AWA) / noise
            slopes.append(0.5 * (residual - sums.n))
        state["gradient"] = np.array(slopes)        # with respect to log(hyperparameters)
        return state

    @staticmethod
    def _outer(u, N):
        u = u.reshape(N, N)
        return np.stack([u * _shifted(u, *o) for o in _OFFSETS]).reshape(len(_OFFSETS), -1)

    def _current(self, variances=False):
        if self._state is None: self._state = self._evaluate(self.hyperparameters, self.nodes)
        if variances and "Z" not in self._state: self._state["Z"] = self._state["factor"].inverse_stencil()
        return self._state

    def log_likelihood(self, hyperparameters=None):
        """The log marginal likelihood."""
        if hyperparameters is None: return self._current()["log likelihood"]
        return self._evaluate(np.asarray(hyperparameters, dtype=float), self.nodes)["log likelihood"]

    def log_likelihood_gradient(self, hyperparameters=None):
        """Its gradient with respect to the hyperparameters."""
        hps = self.hyperparameters if hyperparameters is None else np.asarray(hyperparameters, dtype=float)
        return self._evaluate(hps, self.nodes, gradient=True)["gradient"] / hps

    def train(self, hyperparameter_bounds=None, max_iter=50, coarse_nodes=62):
        """
        Maximize the log marginal likelihood over the logarithms of the hyperparameters. Returns them.

        L-BFGS-B searches a coarse grid, from the current hyperparameters and two other length scales. The best
        result climbs on grids twice as fine each time, until ``nodes`` is reached, by quasi-Newton steps that
        start from the curvature found on the coarse grid: most of the work is done where it is cheap.
        """
        bounds = self.get_hyperparameter_bounds() if hyperparameter_bounds is None \
            else np.array(hyperparameter_bounds, dtype=float)
        if bounds.shape != (len(self.hyperparameters), 2) or not np.all((bounds > 0) & (bounds[:, 1:] > bounds[:, :1])):
            raise ValueError("hyperparameter_bounds must be one row [lower, upper], 0 < lower < upper, "
                             "per hyperparameter.")
        bounds = np.log(bounds)
        levels = [self.nodes]
        while levels[0] // 2 >= min(coarse_nodes, self.nodes):
            levels.insert(0, next(size for size in grid_sizes() if size >= levels[0] // 2))
        starts = [np.clip(np.log(self.hyperparameters), *bounds.T)]
        for factor in (0.05, 0.4):
            other = starts[0].copy()
            other[1:3] = np.clip(np.log(factor * (self.domain[:, 1] - self.domain[:, 0])), *bounds[1:3].T)
            starts.append(other)

        n = len(self.y_data)

        def evaluate(t, nodes):
            state = self._evaluate(np.exp(t), nodes, gradient=True)
            return state["log likelihood"], state["gradient"]

        def objective(t):
            value, slope = evaluate(t, levels[0])
            return -value / n, -slope / n

        results = [minimize(objective, t, jac=True, method="L-BFGS-B", bounds=bounds,
                            options={"maxiter": max_iter, "ftol": 1e-7, "gtol": 1e-6}) for t in starts]
        t = min(results, key=lambda r: r.fun).x
        curvature = self._curvature(lambda t: evaluate(t, levels[0])[1], t, bounds)
        for nodes in levels:
            t, curvature = self._climb(lambda t, nodes=nodes: evaluate(t, nodes), t, curvature, bounds, max_iter)
            logger.debug("GridGP training, {} x {} nodes: hyperparameters {}", nodes, nodes, np.exp(t))
        for nodes in levels[:-1]: del self._sums[nodes]
        self.set_hyperparameters(np.exp(t))
        error = self.grid_error()
        noise = np.sqrt(1 / np.max(self._w) if self.noise_known else self.hyperparameters[3])
        if error > noise and self.nodes < grid_sizes()[-1]:
            warnings.warn(f"The grid of {self.nodes} nodes per axis misses detail of size {error:.2g}, more than "
                          f"the noise ({noise:.2g}). More `nodes` would use the data better.", stacklevel=2)
        return self.get_hyperparameters()

    @staticmethod
    def _curvature(slope, t, bounds, step=1e-3):
        """Minus the Hessian at t, from differences of the gradient, made positive definite."""
        rows = []
        for i in range(len(t)):
            e = np.zeros(len(t))
            e[i] = step if t[i] + step <= bounds[i, 1] else -step
            rows.append(-(slope(t + e) - slope(t)) / e[i])
        values, vectors = np.linalg.eigh((np.array(rows) + np.array(rows).T) / 2)
        values = np.maximum(np.abs(values), 1e-6 * np.abs(values).max() + 1e-12)
        return (vectors * values) @ vectors.T

    @staticmethod
    def _climb(evaluate, t, curvature, bounds, max_iter, gain=0.01):
        """Projected quasi-Newton ascent (BFGS), until the next step promises less than ``gain`` in log-likelihood."""
        value, slope = evaluate(t)
        H = curvature.copy()
        for _ in range(max_iter):
            free = ~(((t <= bounds[:, 0]) & (slope < 0)) | ((t >= bounds[:, 1]) & (slope > 0)))
            step = np.zeros(len(t))
            if free.any(): step[free] = np.linalg.solve(H[np.ix_(free, free)], slope[free])
            if 0.5 * slope @ step < gain: break
            step *= min(1.0, 1.0 / np.abs(step).max())
            for _ in range(10):
                new = np.clip(t + step, *bounds.T)
                new_value, new_slope = evaluate(new)
                if new_value >= value: break
                step = step / 4
            else: break
            s, d = new - t, slope - new_slope
            if s @ d > 1e-10 * np.linalg.norm(s) * np.linalg.norm(d):
                Hs = H @ s
                H = H + np.outer(d, d) / (s @ d) - np.outer(Hs, Hs) / (s @ Hs)
            t, value, slope = new, new_value, new_slope
        return t, H

    def grid_error(self, hyperparameters=None):
        """
        The standard deviation of what the grid cannot show: f minus its interpolation from the four nodes
        around it, under the exact Matern prior, at the center of a cell, where it is largest.
        """
        grid = self._data(self.nodes).grid
        x = np.array([[grid.nodes[d][grid.N // 2:][:2].mean() for d in range(2)]])
        return float(np.sqrt(self._detail_variance(x, *grid.locate(x), grid, hyperparameters)[0]))

    def _detail_variance(self, x, node, a, grid, hyperparameters=None):
        """Prior variance of f(x) - sum_k a_k f(corner k), under the exact kernel."""
        hps = self.hyperparameters if hyperparameters is None else hyperparameters
        corners = [self._positions(node + shift, grid) for shift in grid.corners()]
        v = hps[0] * (1 + sum(ak * ak for ak in a))
        for ak, corner in zip(a, corners): v = v - 2 * ak * _matern1(x - corner, hps)
        for k in range(4):
            for l in range(k): v = v + 2 * a[k] * a[l] * _matern1(corners[k] - corners[l], hps)
        return np.maximum(v, 0.0)

    def _detail_covariance(self, x, node, a, grid):
        """The same for all pairs of points."""
        points = [(np.ones(len(x)), x)] + [(-ak, self._positions(node + shift, grid))
                                           for ak, shift in zip(a, grid.corners())]
        return sum(p[:, None] * matern1(s, t, self.hyperparameters) * q for p, s in points for q, t in points)

    @staticmethod
    def _positions(node, grid):
        return np.stack([grid.nodes[0][node // grid.N], grid.nodes[1][node % grid.N]], axis=1)

    # ---- data --------------------------------------------------------------------------------------------
    def update_gp_data(self, x_new, y_new, noise_variances_new=None, append=True):
        """
        Append data, or replace it with ``append=False``. Appending m points costs O(m) and one new factorization
        at the next question, not a new pass over all points. The grid stays, so new points should lie in ``domain``.
        """
        if self.noise_known != (noise_variances_new is not None):
            raise ValueError("Give noise_variances_new exactly if the GP was built with noise_variances.")
        x, y, w = self._check(x_new, y_new, noise_variances_new)
        if np.any(x < self.domain[:, 0]) or np.any(x > self.domain[:, 1]):
            warnings.warn("Some new points lie outside the domain, where the grid is coarse.", stacklevel=2)
        if append:
            for sums in self._sums.values(): sums.add(x, y, w)
            x, y, w = np.concatenate([self.x_data, x]), np.append(self.y_data, y), np.append(self._w, w)
        else: self._sums = {}
        self.x_data, self.y_data, self._w = x, y, w
        self._state = None

    # ---- posterior ---------------------------------------------------------------------------------------
    def _locate(self, x_pred, grid):
        x = np.asarray(x_pred, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2: raise ValueError("x_pred must have shape (V, 2).")
        if any(np.any((x[:, d] < grid.nodes[d][0]) | (x[:, d] > grid.nodes[d][-1])) for d in range(2)):
            raise ValueError("Some x_pred lie outside the grid, far from the data. Give a larger `domain`.")
        return (x, *grid.locate(x))

    def posterior_mean(self, x_pred):
        """The posterior mean at x_pred, shape (V, 2): a dict with "x" and "m(x)", shape (V)."""
        state = self._current()
        grid, u = state["grid"], state["u"]
        x, node, a = self._locate(x_pred, grid)
        mean = state["mean"] + sum(ak * u[node + shift] for ak, shift in zip(a, grid.corners()))
        return {"x": x, "m(x)": mean}

    def posterior_covariance(self, x_pred, variance_only=False, add_noise=False):
        """
        The posterior variances "v(x)", shape (V), and unless ``variance_only`` the covariance "S", (V, V),
        in a dict. Variances cost O(V) after one pass through the factor; S one solve per point.

        Both include the prior covariance of f minus its interpolation from the grid: what the grid cannot
        show stays unknown, and without it the intervals are too narrow when the noise is low.
        """
        state = self._current(variances=True)
        grid, Z = state["grid"], state["Z"]
        x, node, a = self._locate(x_pred, grid)
        v = sum((1 if k == l else 2) * a[k] * a[l] * Z[entry][node + shift] for k, l, entry, shift in grid.pairs())
        v = v + self._detail_variance(x, node, a, grid)
        S = None
        if not variance_only:
            A = np.zeros((grid.N ** 2, len(x)))
            for ak, shift in zip(a, grid.corners()): A[node + shift, np.arange(len(x))] = ak
            solved = state["factor"].solve(A)
            S = sum(ak[:, None] * solved[node + shift] for ak, shift in zip(a, grid.corners()))
            S = 0.5 * (S + S.T) + self._detail_covariance(x, node, a, grid)
        if add_noise:
            noise = np.mean(1 / self._w) if self.noise_known else self.hyperparameters[3]
            v = v + noise
            if S is not None: S = S + noise * np.eye(len(x))
        return {"x": x, "v(x)": v, "S": S}


def choose_gp(x_data, y_data, noise_variances=None, **kwargs):
    """
    Build the class of Gaussian process that suits the data: a :py:class:`GridGP` or a :py:class:`fvgp.GP`.

    It is a ``GridGP`` for more than ``GRID_MIN_POINTS`` points in two dimensions with one output, if nothing else
    is asked for. Otherwise it is ``GP(x_data, y_data, noise_variances=noise_variances, **kwargs)``, which chooses
    between its dense and its sparse kernel (``kernel_function="auto"``). So any keyword argument of ``GP``
    means a ``GP``.

    Both classes have ``train``, ``posterior_mean``, ``posterior_covariance``, ``log_likelihood`` and
    ``update_gp_data``. The rest of ``GP``, and gpCAM, need a ``GP``; the kernels differ too (Matern with nu = 1
    against 3/2), so the hyperparameters of one do not carry over to the other.

    Parameters
    ----------
    x_data, y_data, noise_variances
        As for ``GP``.
    kwargs
        Further arguments of ``GP``.
    """
    plane = isinstance(x_data, np.ndarray) and x_data.ndim == 2 and x_data.shape[1] == 2
    single = np.ndim(y_data) == 1 or np.shape(y_data)[1:] == (1,)
    if plane and single and len(x_data) > GRID_MIN_POINTS and not kwargs:
        logger.debug("{} points in 2-D: GridGP", len(x_data))
        return GridGP(x_data, y_data, noise_variances=noise_variances)
    from .gp import GP
    return GP(x_data, y_data, noise_variances=noise_variances, **kwargs)


def matern1(x1, x2, hyperparameters):
    """The kernel of :py:class:`GridGP`, exactly: s^2 r K_1(r) with r = sqrt(2) |(x1 - x2) / l|. Usable as a
    ``kernel_function`` of :py:class:`fvgp.GP`; hyperparameters = [s^2, l_x, l_y, ...]."""
    return _matern1(x1[:, None, :] - x2[None, :, :], hyperparameters)


def _matern1(difference, hyperparameters):
    z = difference / np.asarray(hyperparameters)[1:3]
    r = np.maximum(np.sqrt(2.0 * np.sum(z * z, axis=-1)), 1e-10)
    return hyperparameters[0] * r * k1(r)
