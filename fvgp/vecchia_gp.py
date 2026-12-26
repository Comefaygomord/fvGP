"""A Gaussian process for many points in any number of dimensions, by conditioning on neighbors.

Any joint density is a product of conditional ones, p(y) = prod_i p(y_i | y_1, ..., y_{i-1}). Vecchia (1988) keeps,
of all the earlier points, only the m nearest: far ones add little once the near ones are known. Every factor is
then a small Gaussian. With A = K + V the covariance of the m neighbors c and of point i itself, last,

    y_i | y_c ~ N(A_ic A_cc^-1 y_c, d_i),    d_i = A_ii - A_ic A_cc^-1 A_ci,

and one solve with A gives all that is needed: for p = A^-1 e_last, d_i = 1 / p_last, and the standardized residual
is u = p^T y / sqrt(p_last). The gradient needs no inverse either. With b = p / sqrt(p_last) and
a = (A_cc^-1 y_c, 0) it is, for any hyperparameter t, the sum over the points of

    d log p_i / dt = < G, dA / dt >,    G = ((u^2 - 1) b b^T + u (a b^T + b a^T)) / 2.

What this buys: O(n m^3) operations and O(n m) memory in any number of dimensions, nothing that fills in, and
independent small problems, solved in batches on all threads. The product of the conditionals is itself a Gaussian
with the precision matrix B^T D^-1 B, B triangular with unit diagonal and D > 0, so the approximation is a valid
Gaussian process for every choice of neighbors.

The points are taken in random order, so that the first ones cover the whole domain and later ones fill the gaps,
and "nearest" is measured in units of the length scales. Both follow Katzfuss, Guinness and Lawrence, "Scaled
Vecchia approximation for fast computer-model emulation" (https://arxiv.org/abs/2005.00386).

The same factors, written as a sparse triangular W with W^T W close to (K + V)^-1, also precondition the exact
system (Schaefer, Katzfuss and Owhadi, https://arxiv.org/abs/2004.14455): ``posterior_mean(x, exact=True)`` uses
all the data in a few conjugate-gradient iterations.
dev/vecchia.md has the measurements.
"""
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from loguru import logger
from scipy.linalg import lapack, solve_triangular
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from . import quasi_newton
from .grid_gp import _threads

_BLOCK = 2 ** 20                # bytes of one batch of small matrices: about what fits into the cache of a core
_SCREENING = 12                 # iterations from every start before the best is chosen
_BRUTE = 6000                   # up to this many points, neighbors are found from all distances
_STORED = 2 ** 31               # bytes up to which the exact mean stores K
_SINGLE = 1e-8                  # it may do so in single precision if noise / s^2 > _SINGLE n: round-off adds up to that


def _map(work, tasks):
    """work(task) for all tasks on all threads, each with a single-threaded BLAS."""
    tasks = list(tasks)
    with threadpool_limits(limits=1, user_api="blas"):
        if _threads() == 1 or len(tasks) == 1: return [work(task) for task in tasks]
        with ThreadPoolExecutor(_threads()) as pool: return list(pool.map(work, tasks))


def _slices(start, stop, size):
    return [slice(i, min(i + size, stop)) for i in range(start, stop, size)]


def _nearest(x, points, m, limits=None):
    """
    The numbers of the m ``points`` nearest to each x, shape (len(x), m), from all distances. With ``limits``,
    x[i] only sees points[:limits[i]], and -1 fills the places for which there are too few.
    """
    out = np.empty((len(x), m), dtype=np.int64)
    center = points.mean(axis=0)                                # |x|^2 far from 0 would drown the distances
    x, points = x - center, points - center
    squares = np.einsum("ij,ij->i", points, points)

    def work(part):
        distances = squares - 2.0 * x[part] @ points.T          # up to a constant per row
        if limits is not None: distances[np.arange(len(points)) >= limits[part, None]] = np.inf
        near = np.argpartition(distances, m - 1, axis=1)[:, :m] if m < len(points) \
            else np.broadcast_to(np.arange(m), (len(distances), m))
        out[part] = np.where(np.isfinite(np.take_along_axis(distances, near, axis=1)), near, -1)

    _map(work, _slices(0, len(x), max(1, 2 ** 22 // len(points))))
    return out


def _earlier_neighbors(x, m, eps=0.0):
    """For every point the m nearest of those before it, (n, m), -1 where there are fewer. With ``eps`` they may be
    farther than the nearest by the factor 1 + eps, which makes the search faster in many dimensions."""
    n = len(x)
    start = min(n, _BRUTE)
    out = np.full((n, m), -1, dtype=np.int64)
    k = min(m, start)
    out[:start, :k] = _nearest(x[:start], x[:start], k, np.arange(start))
    while start < n:
        # at least half of the points of this tree come before any of the points asked for
        stop = min(n, 2 * start)
        tree, todo, k = cKDTree(x[:stop]), np.arange(start, stop), 2 * m + 10
        while len(todo):
            k = min(k, stop)
            found = tree.query(x[todo], k=k, eps=eps, workers=_threads())[1]
            earlier = found < todo[:, None]
            enough = earlier.sum(axis=1) >= m
            first = np.argsort(~earlier[enough], axis=1, kind="stable")[:, :m]
            out[todo[enough]] = np.take_along_axis(found[enough], first, axis=1)
            todo, k = todo[~enough], 2 * k
        start = stop
    return out


def matern(x1, x2, hyperparameters, nu=1.5):
    """
    The kernel of :py:class:`VecchiaGP`, with d = |(x1 - x2) / l| and hyperparameters = [s^2, l_1, ..., l_D, ...]:
    s^2 (1 + r) exp(-r), r = sqrt(3) d, for nu = 3/2, the default kernel of :py:class:`fvgp.GP`;
    s^2 (1 + r + r^2 / 3) exp(-r), r = sqrt(5) d, for nu = 5/2.
    """
    scales = np.asarray(hyperparameters)[1:1 + x1.shape[1]]
    return hyperparameters[0] * _correlation((x1 / scales)[None], (x2 / scales)[None], nu)[0][0]


def _correlation(x1, x2, nu):
    """
    The kernel k(d) for s^2 = 1 and its slope g = -2 dk / d(d^2), for batches of point sets that are already divided
    by the length scales; so dk / dlog(l_j) = g (x1_j - x2_j)^2.
    """
    center = x2[:, -1:]                                          # keeps the round-off relative to the neighborhood
    x1, x2 = x1 - center, x2 - center
    r = x1 @ x2.transpose(0, 2, 1)
    r *= -2.0
    r += np.einsum("bij,bij->bi", x1, x1)[:, :, None]
    r += np.einsum("bij,bij->bi", x2, x2)[:, None, :]
    np.maximum(r, 0.0, out=r)
    r *= 2.0 * nu
    if nu == 1.5:
        np.sqrt(r, out=r)
        g = np.exp(-r)
        r += 1.0
        r *= g
        g *= 3.0
        return r, g
    root = np.sqrt(r)
    g = np.exp(-root)
    root += 1.0
    r /= 3.0
    r += root
    r *= g
    g *= root
    g *= 5.0 / 3.0
    return r, g


def _half_solve(L, b, transposed=False):
    """L^-1 b, or L^-T b, for one lower triangular matrix in C order."""
    return lapack.dtrtrs(L.T, b, lower=0, trans=0 if transposed else 1)[0]


class VecchiaGP:
    """
    Gaussian process regression for many points in any number of dimensions, on an ordinary computer.

    The kernel is the default kernel of :py:class:`fvgp.GP`, a Matern kernel with nu = 3/2 and one length scale per
    dimension (or its smoother sibling, nu = 5/2), and the prior mean is a constant. Instead of the full covariance
    matrix, every point is conditioned on its nearest neighbors among the points before it (Vecchia's approximation,
    see the module).
    With all points as neighbors the result is that of ``GP``, exactly.

    Parameters
    ----------
    x_data : np.ndarray
        Input positions of shape (n, D).
    y_data : np.ndarray
        Observations of shape (n) or (n, 1).
    init_hyperparameters : np.ndarray, optional
        [s^2, l_1, ..., l_D, noise variance]; without the last one if ``noise_variances`` is given.
        The default is a rough guess from the data, meant to be trained.
    noise_variances : np.ndarray, optional
        Known noise variances of shape (n). By default, one variance is a hyperparameter. Variances below 1e-10
        times the variance of ``y_data`` are raised to it: repeated points could not be told from round-off.
    neighbors : int, optional
        Neighbors per point in the likelihood. The default is 30. Time grows with its square to cube.
    prediction_neighbors : int, optional
        Data points each prediction is conditioned on. The default is 200.
    prior_mean : float, optional
        The constant prior mean. By default the average of ``y_data``, which follows new data.
    seed : int, optional
        Seed of the random order of the points.
    nu : float, optional
        Smoothness of the Matern kernel, 1.5 (default) or 2.5. For smooth functions 2.5 is more accurate; the higher
        ``log_likelihood()`` after training tells which one fits the data.

    Attributes
    ----------
    hyperparameters : np.ndarray
    """

    def __init__(self, x_data, y_data, init_hyperparameters=None, noise_variances=None, neighbors=30,
                 prediction_neighbors=200, prior_mean=None, seed=0, nu=1.5):
        if neighbors < 1 or prediction_neighbors < 1: raise ValueError("At least one neighbor is needed.")
        self.neighbors, self.prediction_neighbors = int(neighbors), int(prediction_neighbors)
        if nu not in (1.5, 2.5): raise ValueError("nu must be 1.5 or 2.5.")
        self.nu = nu
        self.noise_known = noise_variances is not None
        self.prior_mean = prior_mean
        self._rng = np.random.default_rng(seed)
        self._set_data(*self._check(x_data, y_data, noise_variances))
        variance = max(float(np.var(self.y_data)), 1e-12)
        guess = np.concatenate([[variance], 0.5 * self._width(), [] if self.noise_known else [0.1 * variance]])
        self.set_hyperparameters(guess if init_hyperparameters is None else init_hyperparameters)

    @staticmethod
    def _check(x, y, noise_variances):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or x.shape[1] == 0: raise ValueError("VecchiaGP needs x_data of shape (n, D).")
        if y.shape not in ((len(x),), (len(x), 1)) or len(x) == 0:
            raise ValueError("y_data must have shape (n) or (n, 1), one value per point.")
        v = None
        if noise_variances is not None:
            v = np.asarray(noise_variances, dtype=float)
            if v.shape != (len(x),) or not np.all(v > 0):
                raise ValueError("noise_variances must be n positive numbers.")
        if not (np.isfinite(x).all() and np.isfinite(y).all() and (v is None or np.isfinite(v).all())):
            raise ValueError("The data contain NaN or infinity.")
        return x, y.reshape(-1), v

    def _set_data(self, x, y, v):
        if v is not None: v = np.maximum(v, 1e-10 * max(float(np.var(y)), 1e-300))
        self.x_data, self.y_data, self.noise_variances = x, y, v
        self._order = self._rng.permutation(len(x))
        self._neighbors = self._shared = None

    def _mean(self):
        return float(np.mean(self.y_data)) if self.prior_mean is None else self.prior_mean

    def _width(self):
        width = np.ptp(self.x_data, axis=0)
        return np.where(width > 0, width, 1.0)

    # ---- hyperparameters ---------------------------------------------------------------------------------
    def set_hyperparameters(self, hps):
        """Use these hyperparameters from now on."""
        hps = np.array(hps, dtype=float)
        if hps.shape != (self.x_data.shape[1] + (1 if self.noise_known else 2),) or not np.all(hps > 0):
            raise ValueError("The hyperparameters are [s^2, l_1, ..., l_D] and, unless noise_variances were given, "
                             "the noise variance; all positive.")
        self.hyperparameters = hps
        self._neighbors = self._shared = None

    def get_hyperparameters(self):
        return self.hyperparameters.copy()

    def get_hyperparameter_bounds(self):
        """The bounds ``train`` uses by default."""
        variance = max(float(np.var(self.y_data)), 1e-12)
        bounds = [[1e-3 * variance, 1e3 * variance]] + [[1e-2 * w, 1e2 * w] for w in self._width()]
        return np.array(bounds + ([] if self.noise_known else [[1e-8 * variance, 10.0 * variance]]))

    # ---- likelihood --------------------------------------------------------------------------------------
    def _find_neighbors(self, hps, n, m, eps=0.0):
        """The neighbors of the first n points in the random order, as places in that order."""
        order = self._order[:n]
        return _earlier_neighbors(self.x_data[order] / hps[1:1 + self.x_data.shape[1]], min(m, max(n - 1, 1)), eps)

    def _systems(self, hps, near):
        """
        A function of a slice of the points, for their systems of equations: the places of the neighbors and, last,
        of the points themselves, which of these are missing (None if none is), their scaled positions, their
        noise, A = K + V and the slope of K.
        """
        n, m = near.shape
        order = self._order[:n]
        x = self.x_data[order] / hps[1:1 + self.x_data.shape[1]]
        noise = self.noise_variances[order] if self.noise_known else np.full(n, hps[-1])

        def systems(part):
            points = np.column_stack([near[part], np.arange(n)[part]])
            missing = points < 0 if part.start < m else None       # only the first m points lack neighbors
            X, V, last = x[points], noise[points], np.arange(m + 1)
            A, slope = _correlation(X, X, self.nu)
            A *= hps[0]
            slope *= hps[0]
            if missing is not None:                                 # independent of the rest
                A[missing[:, :, None] | missing[:, None, :]] = 0.0
                slope[missing[:, :, None] | missing[:, None, :]] = 0.0
                V = np.where(missing, 1.0, V)
            A[:, last, last] += V
            return points, missing, X, V, A, slope

        return systems

    def _batches(self, near):
        n, m = near.shape
        size = max(1, _BLOCK // (8 * (m + 1) ** 2))
        return _slices(0, min(m, n), size) + _slices(min(m, n), n, size)

    def _evaluate(self, hps, near, gradient=False):
        """Log-likelihood of the points that ``near`` lists neighbors for, and its gradient in log(hps)."""
        n = len(near)
        y, systems = self.y_data[self._order[:n]] - self._mean(), self._systems(hps, near)

        def work(part):
            points, missing, X, V, A, E = systems(part)
            Y = y[points] if missing is None else np.where(missing, 0.0, y[points])
            right = np.zeros(Y.shape + (2,))
            right[:, -1, 0] = 1.0
            right[..., 1] = Y
            solved = np.linalg.solve(A, right)
            p, q = solved[..., 0], solved[..., 1]
            root = np.sqrt(p[:, -1])
            b = p / root[:, None]
            u = q[:, -1] / root
            value = np.sum(np.log(root) - 0.5 * u * u)
            if not gradient: return value, 0.0
            a = q - b * u[:, None]
            c = 0.5 * (u * u - 1.0)
            # G = b s^T + s b^T
            s = 0.5 * (c[:, None] * b + u[:, None] * a)
            # <G, A> = c, because A b = e_last / root and a_last = 0
            diagonal = 2.0 * b * s * V
            if missing is not None: diagonal[missing] = 0.0
            of_noise = diagonal.sum()
            # W = E G, E the slope of K; it is symmetric, so with w = W 1
            # sum_ij W_ij (x_i - x_j)^2 = 2 sum_i w_i x_i^2 - 2 x^T W x
            X = X - X[:, -1:]
            WX = b[:, :, None] * (E @ (s[:, :, None] * X)) + s[:, :, None] * (E @ (b[:, :, None] * X))
            w = b * (E @ s[:, :, None])[..., 0] + s * (E @ b[:, :, None])[..., 0]
            of_scales = 2.0 * np.einsum("bid,bid->d", X, w[:, :, None] * X - WX)
            return value, np.concatenate([[c.sum() - of_noise], of_scales, [] if self.noise_known else [of_noise]])

        results = _map(work, self._batches(near))
        return sum(r[0] for r in results) - 0.5 * n * np.log(2.0 * np.pi), sum(r[1] for r in results)

    def _current_neighbors(self):
        if self._neighbors is None:
            self._neighbors = self._find_neighbors(self.hyperparameters, len(self.y_data), self.neighbors)
        return self._neighbors

    def _at(self, hyperparameters):
        """Hyperparameters and the neighbors that belong to them."""
        if hyperparameters is None: return self.hyperparameters, self._current_neighbors()
        hps = np.asarray(hyperparameters, dtype=float)
        return hps, self._find_neighbors(hps, len(self.y_data), self.neighbors)

    def log_likelihood(self, hyperparameters=None):
        """The (approximate) log marginal likelihood."""
        return float(self._evaluate(*self._at(hyperparameters))[0])

    def log_likelihood_gradient(self, hyperparameters=None):
        """Its gradient with respect to the hyperparameters, for fixed neighbors."""
        hps, near = self._at(hyperparameters)
        return self._evaluate(hps, near, gradient=True)[1] / hps

    def train(self, hyperparameter_bounds=None, max_iter=50, coarse_points=1000):
        """
        Maximize the log marginal likelihood over the logarithms of the hyperparameters. Returns them.

        L-BFGS-B starts from the current hyperparameters and two other sets of length scales, on the first
        ``coarse_points`` points of the random order, and the best of them after a few steps goes on. It then climbs on
        four times as many points each time, until all are used, by quasi-Newton steps that start from the curvature
        found before. The neighbors are chosen again whenever the length scales have moved; in between the objective is smooth. After appends of
        less than a fifth of the data only the last steps are done, from the last optimum.
        """
        bounds = self.get_hyperparameter_bounds() if hyperparameter_bounds is None \
            else np.array(hyperparameter_bounds, dtype=float)
        if bounds.shape != (len(self.hyperparameters), 2) or not np.all((bounds > 0) & (bounds[:, 1:] > bounds[:, :1])):
            raise ValueError("hyperparameter_bounds must be one row [lower, upper], 0 < lower < upper, "
                             "per hyperparameter.")
        bounds, n, D = np.log(bounds), len(self.y_data), self.x_data.shape[1]
        sizes = [n]
        while sizes[0] > 1.5 * coarse_points: sizes.insert(0, max(coarse_points, sizes[0] // 4))

        # half as far again as the nearest is near enough while searching, and several times faster to find
        eps = 0.5 if D >= 6 else 0.0

        def evaluate(t, near):
            return self._evaluate(np.exp(t), near, gradient=True)

        def negative(t, near):
            value, slope = evaluate(t, near)
            return -value / len(near), -slope / len(near)

        def search(t, rounds, iterations):
            for _ in range(rounds):
                near = self._find_neighbors(np.exp(t), sizes[0], self.neighbors, eps)
                found = minimize(negative, t, args=(near,), jac=True, method="L-BFGS-B", bounds=bounds,
                                 options={"maxiter": iterations, "ftol": 1e-6, "gtol": 1e-5})
                moved = np.max(np.abs(found.x - t)[1:1 + D])
                t = found.x
                if moved < 0.05: break
            return found

        starts, resume = [np.clip(np.log(self.hyperparameters), *bounds.T)], self._resumed(hyperparameter_bounds)
        if resume is None:
            for factor in (0.15, 1.5):
                other = starts[0].copy()
                other[1:1 + D] = np.clip(np.log(factor * self._width()), *bounds[1:1 + D].T)
                starts.append(other)
            # a few steps tell which start is the best, and only that one goes on
            t = min((search(t, 1, min(max_iter, _SCREENING)) for t in starts), key=lambda found: found.fun).x
            t = search(t, 2, max_iter).x
            near = self._find_neighbors(np.exp(t), sizes[0], self.neighbors, eps)
            curvature, before = quasi_newton.curvature(lambda t: evaluate(t, near)[1], t, bounds), sizes[0]
        else:
            t, curvature, before = starts[0], resume.curvature, resume.points
            sizes = [size for size in sizes if size > before] or [n]
        for before, size in zip([before] + sizes, sizes):
            # at (almost) no noise the likelihood of log(noise) is flat, and more data could not raise it again
            if not self.noise_known:
                t[-1] = np.clip(max(t[-1], np.log(1e-2 * np.var(self.y_data) + 1e-300)), *bounds[-1])
            curvature = curvature * (size / before)
            for _ in range(5):
                near = self._find_neighbors(np.exp(t), size, self.neighbors, eps)
                old = t
                t, _, curvature = quasi_newton.climb(lambda t: evaluate(t, near), t, curvature, bounds, max_iter)
                if np.max(np.abs(t - old)[1:1 + D]) < 0.05: break
            logger.debug("VecchiaGP training, {} points: hyperparameters {}", size, np.exp(t))
        self.set_hyperparameters(np.exp(t))
        self._trained = quasi_newton.trained_state(self.hyperparameters, curvature, n, resume)
        return self.get_hyperparameters()

    _start = _trained = None

    def _resume(self, trained):
        """Let the next ``train()`` go on from ``trained``, the ``_trained`` of such a GP on part of this data, or on data
        like it, whose hyperparameters this one was made with. The search for a start is left out then, unless the
        hyperparameters change before or bounds are given."""
        self._start = trained

    def _resumed(self, hyperparameter_bounds):
        few_new = self._start is None and quasi_newton.still_good(self._trained, len(self.y_data))
        start, self._start = self._trained if few_new else self._start, None
        same = start is not None and hyperparameter_bounds is None and \
            np.array_equal(start.hyperparameters, self.hyperparameters)
        return start if same else None

    # ---- data --------------------------------------------------------------------------------------------
    def update_gp_data(self, x_new, y_new, noise_variances_new=None, append=True):
        """Append data, or replace it with ``append=False``. The hyperparameters stay."""
        if self.noise_known != (noise_variances_new is not None):
            raise ValueError("Give noise_variances_new exactly if the GP was built with noise_variances.")
        x, y, v = self._check(x_new, y_new, noise_variances_new)
        if x.shape[1] != self.x_data.shape[1]: raise ValueError("The new points have another number of dimensions.")
        if append:
            x, y = np.concatenate([self.x_data, x]), np.append(self.y_data, y)
            if self.noise_known: v = np.append(self.noise_variances, v)
        else: self._trained = None
        self._set_data(x, y, v)

    # ---- posterior ---------------------------------------------------------------------------------------
    def _points(self, x_pred):
        x = np.asarray(x_pred, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.x_data.shape[1]:
            raise ValueError(f"x_pred must have shape (V, {self.x_data.shape[1]}).")
        return x

    def _state(self):
        """What predictions share until the data or the hyperparameters change."""
        settings = self.prediction_neighbors, self.prior_mean
        if self._shared is None or self._shared["settings"] != settings:
            D, n = self.x_data.shape[1], len(self.y_data)
            noise = self.noise_variances if self.noise_known else np.full(n, self.hyperparameters[-1])
            X = self.x_data / self.hyperparameters[1:1 + D]
            self._shared = {"settings": settings, "x": X, "y": self.y_data - self._mean(),
                            "noise": np.maximum(noise, 1e-11 * self.hyperparameters[0]),
                            "tree": cKDTree(X) if n > _BRUTE and D < 6 else None}
        return self._shared

    def _by_neighborhood(self, x, points, noise, near, work):
        """
        work(i, c, L, k) for every distinct row c of ``near``: i the rows that share it, L the Cholesky factor of the
        covariance of points[c], k its covariance with x[i]. Points close together share their neighbors, and so
        one factorization; an optimizer that asks for finite differences profits most.
        """
        near = np.sort(near, axis=1)
        order = np.lexsort(near.T[::-1])
        new = np.any(near[order[1:]] != near[order[:-1]], axis=1)
        groups = np.split(order, np.flatnonzero(new) + 1)
        m, s2 = near.shape[1], self.hyperparameters[0]
        diagonal = np.arange(m)

        def batch(part):
            rows = groups[part]
            c = near[[i[0] for i in rows]]
            A = s2 * _correlation(points[c], points[c], self.nu)[0]
            A[:, diagonal, diagonal] += noise[c]
            for i, ci, L in zip(rows, c, np.linalg.cholesky(A)):
                work(i, ci, L, s2 * _correlation(points[ci][None], x[i][None], self.nu)[0][0])

        _map(batch, _slices(0, len(groups), max(1, 4 * _BLOCK // (8 * m * m))))

    def _predict(self, x, neighbors=None):
        """Posterior mean and variance of f at every x, each from its own nearest data points."""
        state, m = self._state(), min(neighbors or self.prediction_neighbors, len(self.y_data))
        last = state.get("last")                                    # ucb, for one, asks for the mean, then the variance
        if last is not None and last[0] == m and np.array_equal(last[1], x): return last[2]
        X, scaled, mean = state["x"], x / self.hyperparameters[1:1 + x.shape[1]], self._mean()
        if state["tree"] is None: near = _nearest(scaled, X, m)
        else: near = state["tree"].query(scaled, k=np.arange(1, m + 1), workers=_threads())[1]
        means, variances = np.empty(len(x)), np.empty(len(x))

        def work(i, c, L, k):
            h = _half_solve(L, np.column_stack([state["y"][c], k]))
            means[i] = mean + h[:, 0] @ h[:, 1:]
            variances[i] = self.hyperparameters[0] - np.einsum("ij,ij->j", h[:, 1:], h[:, 1:])

        self._by_neighborhood(scaled, X, state["noise"], near, work)
        state["last"] = m, x.copy(), (means, np.maximum(variances, 0.0))
        return state["last"][2]

    def posterior_mean(self, x_pred, exact=False):
        """
        The posterior mean at x_pred, shape (V, D): a dict with "x" and "m(x)", shape (V).

        By default every prediction uses its ``prediction_neighbors`` nearest data points. With ``exact=True`` it uses
        all of them, which is more accurate where the function is smooth compared with the distance between
        the points, mostly in 4 dimensions and more. The first call then solves an (n x n) system, in O(n^2)
        operations (seconds for 20 000 points); the solution is kept until the data or the hyperparameters change.
        """
        x = self._points(x_pred)
        if not exact: return {"x": x, "m(x)": self._predict(x)[0].copy()}
        state = self._state()
        if "weights" not in state: state["weights"] = self._exact_weights()
        scaled, out = x / self.hyperparameters[1:1 + x.shape[1]], np.empty(len(x))

        def work(part):
            K = _correlation(scaled[part][None], state["x"][None], self.nu)[0][0]
            out[part] = self._mean() + self.hyperparameters[0] * (K @ state["weights"])

        _map(work, _slices(0, len(x), max(1, 2 ** 18 // len(self.y_data))))
        return {"x": x, "m(x)": out}

    def leave_one_out(self):
        """
        What the GP predicts for every observation from the others, with the hyperparameters in force: a dict with "x",
        "m(x)" and "v(x)", shape (V), the variance that of an observation.

        No new GPs are needed. With the posterior variance u_i of f at a data point and its noise s_i, the diagonal of
        (K + V)^-1 is q_i = 1 / s_i - u_i / s_i^2, and the prediction without y_i is y_i - r_i / q_i with the variance 1 / q_i, where
        r_i = (y_i - m(x_i)) / s_i.
        """
        mean, variance, rest = self._at_data()
        noise = self.noise_variances if self.noise_known else np.full(len(self.y_data), self.hyperparameters[-1])
        q = np.maximum(1. - variance / noise, 1e-12) / noise
        return {"x": self.x_data, "m(x)": self.y_data - (self.y_data - mean) / noise / q, "v(x)": 1. / q + rest}

    def _at_data(self):
        """Mean and variance of the posterior at the data points, and the variance that only new points have."""
        return *self._predict(self.x_data), 0.

    def _precision_factor(self, neighbors):
        """Sparse W with W^T W close to (K + V)^-1: a row per point i, b_i in the notation of the module."""
        near = self._find_neighbors(self.hyperparameters, len(self.y_data), neighbors)
        n, m = near.shape
        systems = self._systems(self.hyperparameters, near)
        points, rows = np.empty((n, m + 1), dtype=np.int64), np.empty((n, m + 1))

        def work(part):
            points[part], _, _, _, A, _ = systems(part)
            last = np.zeros(points[part].shape + (1,))
            last[:, -1] = 1.0
            p = np.linalg.solve(A, last)[..., 0]
            rows[part] = p / np.sqrt(p[:, -1:])

        _map(work, self._batches(near))
        there = points >= 0
        return csr_matrix((rows[there], (np.nonzero(there)[0], self._order[points[there]])), shape=(n, n))

    def _exact_weights(self, tolerance=1e-4):
        """
        (K + V)^-1 (y - mean) by conjugate gradients, preconditioned with the approximation itself, until the
        residual has shrunk by ``tolerance`` in the norm of the preconditioner. K is stored if it fits: in double
        precision, else in single, with restarts from the residual in double precision; else it is computed anew
        for every product.
        """
        state, n, s2 = self._state(), len(self.y_data), self.hyperparameters[0]
        X, y, noise = state["x"], state["y"], state["noise"]
        W = self._precision_factor(60)
        Wt = W.T.tocsr()
        parts = _slices(0, n, max(1, 2 ** 18 // n))

        def rows(part): return _correlation(X[part][None], X[None], self.nu)[0][0]

        stored = None
        if 8 * n * n <= _STORED: stored = np.empty((n, n))
        elif 4 * n * n <= _STORED and noise.min() > _SINGLE * n * s2: stored = np.empty((n, n), np.float32)
        if stored is not None: _map(lambda part: stored.__setitem__(part, rows(part)), parts)

        def times(p, K=None):
            """(K + V) p, from the stored K or from the kernel."""
            out = np.empty(n)
            if K is not None: out[:] = K @ p.astype(K.dtype)
            else: _map(lambda part: out.__setitem__(part, rows(part) @ p), parts)
            return s2 * out + noise * p

        weights, r = np.zeros(n), y.copy()
        z = Wt @ (W @ r)
        goal, iterations = tolerance ** 2 * (r @ z), 0
        for _ in range(6):
            start = rz = r @ z
            if rz <= goal: break
            p, old, last = z, weights.copy(), iterations + 100       # with this preconditioner 5 to 40 are normal
            target = max(0.25 * goal, 1e-8 * rz)                     # what single precision can deliver in one go
            while rz > target and iterations < last:
                Ap = times(p, stored)
                step = rz / (p @ Ap)
                weights += step * p
                r = r - step * Ap
                z = Wt @ (W @ r)
                before, rz = rz, r @ z
                p, iterations = z + rz / before * p, iterations + 1
            r = y - times(weights)
            z = Wt @ (W @ r)
            if stored is not None and r @ z > 0.1 * start:            # lost to round-off: again without storing K
                stored, weights = None, old
                r = y - times(weights)
                z = Wt @ (W @ r)
        logger.debug("VecchiaGP exact mean: {} CG iterations for {} points", iterations, n)
        if r @ z > 100 * goal:
            warnings.warn("The conjugate gradients of the exact posterior mean did not converge; the noise may be too "
                          "small for the length scales.", stacklevel=3)
        return weights

    def posterior_covariance(self, x_pred, variance_only=False, add_noise=False):
        """
        The posterior variances "v(x)", shape (V), and unless ``variance_only`` the covariance "S", (V, V), in a dict.

        For the correlations in S the predictions are conditioned on each other as well: each on its nearest
        neighbors among the data and the x_pred before it. The variances are the same with and without S.
        """
        x = self._points(x_pred)
        v, S = self._predict(x)[1].copy(), None
        if not variance_only: S = self._joint_covariance(x, v)
        if add_noise:
            noise = np.mean(self.noise_variances) if self.noise_known else self.hyperparameters[-1]
            v = v + noise
            if S is not None: S = S + noise * np.eye(len(x))
        return {"x": x, "v(x)": v, "S": S}

    def _with_predictions(self, scaled):
        """The scaled data and x_pred, and their noise: a little that keeps repeated x_pred solvable."""
        state = self._state()
        return np.concatenate([state["x"], scaled]), \
            np.append(state["noise"], np.full(len(scaled), 1e-10 * self.hyperparameters[0]))

    def _joint_covariance(self, x, variances):
        """
        S = (I - W)^-1 diag(d) (I - W)^-T, from f(x_i) = sum_j W_ij f(x_j) + (terms in the data) + N(0, d_i), with j
        among the earlier x_pred only: positive semidefinite whatever the neighbors. Neighbors spent on other x_pred
        are missing among the data, so S is scaled to the variances from the data alone, which are better.
        """
        n, V, s2 = len(self.y_data), len(x), self.hyperparameters[0]
        X, noise = self._with_predictions(x / self.hyperparameters[1:1 + x.shape[1]])
        near = _nearest(X[n:], X, min(self.prediction_neighbors, n), n + np.arange(V))
        W, d = np.zeros((V, V)), np.empty(V)

        def work(i, c, L, k):
            h = _half_solve(L, k)
            w = _half_solve(L, h, transposed=True)
            d[i] = np.maximum(s2 - np.einsum("ij,ij->j", h, h), 0.0)
            W[np.ix_(i, c[c >= n] - n)] = w[c >= n].T

        self._by_neighborhood(X[n:], X, noise, near, work)
        root = solve_triangular(np.eye(V) - W, np.diag(np.sqrt(d)), lower=True, unit_diagonal=True)
        root *= np.sqrt(variances / np.maximum(np.einsum("ij,ij->i", root, root), 1e-300))[:, None]
        return root @ root.T

    def posterior_blocks(self, x_ref, x_pred):
        """
        The joint posterior of f at M reference points and at each of V points, without the covariances
        between these V: what lookahead acquisition functions need, at the price of variances.

        Returns the mean (M) and covariance (M, M) at ``x_ref``, the mean (V) and variance (V) at ``x_pred``, and the
        covariance (M, V) between them. Every x_pred is conditioned on its nearest neighbors among the data and x_ref.
        """
        x_ref, x = self._points(x_ref), self._points(x_pred)
        state, n, s2, mean = self._state(), len(self.y_data), self.hyperparameters[0], self._mean()
        scales = self.hyperparameters[1:1 + x.shape[1]]
        if "reference" not in state or not np.array_equal(state["reference"][0], x_ref):
            means, variances = self._predict(x_ref)
            state["reference"] = (x_ref.copy(), means, self._joint_covariance(x_ref, variances),
                                  *self._with_predictions(x_ref / scales))
        _, reference, S, X, noise = state["reference"]
        means, variances, cross = np.empty(len(x)), np.empty(len(x)), np.empty((len(x_ref), len(x)))
        values, scaled = np.append(state["y"], reference - mean), x / scales

        def work(i, c, L, k):
            h = _half_solve(L, k)
            w, to = _half_solve(L, h, transposed=True), c >= n
            means[i] = mean + values[c] @ w
            cross[:, i] = part = S[:, c[to] - n] @ w[to]
            variances[i] = np.maximum(s2 - np.einsum("ij,ij->j", h, h), 0.0) \
                + np.einsum("ij,ij->j", w[to], part[c[to] - n])

        near = _nearest(scaled, X, min(self.prediction_neighbors, len(X)))
        if len(x): self._by_neighborhood(scaled, X, noise, near, work)
        return reference, S, means, variances, cross
