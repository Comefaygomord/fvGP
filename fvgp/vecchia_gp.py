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
dev/vecchia.md has the measurements.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from loguru import logger
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .grid_gp import GridGP, _threads

_BLOCK = 2 ** 20                # bytes of one batch of small matrices: about what fits into the cache of a core
_BRUTE = 6000                   # up to this many points, neighbors are found from all distances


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
    squares = np.einsum("ij,ij->i", points, points)

    def work(part):
        distances = squares - 2.0 * x[part] @ points.T          # up to a constant per row
        if limits is not None: distances[np.arange(len(points)) >= limits[part, None]] = np.inf
        near = np.argpartition(distances, m - 1, axis=1)[:, :m] if m < len(points) \
            else np.broadcast_to(np.arange(m), (len(distances), m))
        out[part] = np.where(np.isfinite(np.take_along_axis(distances, near, axis=1)), near, -1)

    _map(work, _slices(0, len(x), max(1, 2 ** 22 // len(points))))
    return out


def _earlier_neighbors(x, m):
    """For every point the m nearest of those before it, (n, m), -1 where there are fewer."""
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
            found = tree.query(x[todo], k=k, workers=_threads())[1]
            earlier = found < todo[:, None]
            enough = earlier.sum(axis=1) >= m
            first = np.argsort(~earlier[enough], axis=1, kind="stable")[:, :m]
            out[todo[enough]] = np.take_along_axis(found[enough], first, axis=1)
            todo, k = todo[~enough], 2 * k
        start = stop
    return out


def matern32(x1, x2, hyperparameters):
    """The kernel of :py:class:`VecchiaGP`: s^2 (1 + r) exp(-r), r = sqrt(3) |(x1 - x2) / l|, which is the default
    kernel of :py:class:`fvgp.GP`. hyperparameters = [s^2, l_1, ..., l_D, ...]."""
    scales = np.asarray(hyperparameters)[1:1 + x1.shape[1]]
    e, r = _exponential((x1 / scales)[None], (x2 / scales)[None])
    return hyperparameters[0] * ((1.0 + r) * e)[0]


def _exponential(x1, x2):
    """exp(-r) and r for batches of point sets that are already divided by the length scales."""
    center = x2[:, -1:]                                          # keeps the round-off relative to the neighborhood
    x1, x2 = x1 - center, x2 - center
    r = x1 @ x2.transpose(0, 2, 1)
    r *= -2.0
    r += np.einsum("bij,bij->bi", x1, x1)[:, :, None]
    r += np.einsum("bij,bij->bi", x2, x2)[:, None, :]
    np.maximum(r, 0.0, out=r)
    r *= 3.0
    np.sqrt(r, out=r)
    return np.exp(-r), r


class VecchiaGP:
    """
    Gaussian process regression for many points in any number of dimensions, on an ordinary computer.

    The kernel is the default kernel of :py:class:`fvgp.GP`, a Matern kernel with nu = 3/2 and one length scale per
    dimension, and the prior mean is a constant. Instead of the full covariance matrix, every point is
    conditioned on its nearest neighbors among the points before it (Vecchia's approximation, see the module).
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
        Known noise variances of shape (n). By default, one variance is a hyperparameter.
    neighbors : int, optional
        Neighbors per point in the likelihood. The default is 30. Time grows with its square to cube.
    prediction_neighbors : int, optional
        Data points each prediction is conditioned on. The default is 200.
    prior_mean : float, optional
        The constant prior mean. By default the average of ``y_data``, which follows new data.
    seed : int, optional
        Seed of the random order of the points.

    Attributes
    ----------
    hyperparameters : np.ndarray
    """

    def __init__(self, x_data, y_data, init_hyperparameters=None, noise_variances=None, neighbors=30,
                 prediction_neighbors=200, prior_mean=None, seed=0):
        if neighbors < 1 or prediction_neighbors < 1: raise ValueError("At least one neighbor is needed.")
        self.neighbors, self.prediction_neighbors = int(neighbors), int(prediction_neighbors)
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
            if v.shape != (len(x),) or not np.all(v > 0): raise ValueError("noise_variances must be n positive numbers.")
        if not (np.isfinite(x).all() and np.isfinite(y).all() and (v is None or np.isfinite(v).all())):
            raise ValueError("The data contain NaN or infinity.")
        return x, y.reshape(-1), v

    def _set_data(self, x, y, v):
        self.x_data, self.y_data, self.noise_variances = x, y, v
        self._order = self._rng.permutation(len(x))
        self._neighbors = None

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
        self._neighbors = None

    def get_hyperparameters(self):
        return self.hyperparameters.copy()

    def get_hyperparameter_bounds(self):
        """The bounds ``train`` uses by default."""
        variance = max(float(np.var(self.y_data)), 1e-12)
        bounds = [[1e-3 * variance, 1e3 * variance]] + [[1e-2 * w, 1e2 * w] for w in self._width()]
        return np.array(bounds + ([] if self.noise_known else [[1e-8 * variance, 10.0 * variance]]))

    # ---- likelihood --------------------------------------------------------------------------------------
    def _find_neighbors(self, hps, n, m):
        """The neighbors of the first n points in the random order, as places in that order."""
        order = self._order[:n]
        return _earlier_neighbors(self.x_data[order] / hps[1:1 + self.x_data.shape[1]], min(m, max(n - 1, 1)))

    def _evaluate(self, hps, near, gradient=False):
        """Log-likelihood of the points that ``near`` lists neighbors for, and its gradient in log(hps)."""
        n, m = near.shape
        D = self.x_data.shape[1]
        order = self._order[:n]
        x, y = self.x_data[order] / hps[1:1 + D], self.y_data[order] - self._mean()
        noise = self.noise_variances[order] if self.noise_known else np.full(n, hps[-1])

        def work(part):
            points = np.column_stack([near[part], np.arange(n)[part]])
            missing = points < 0 if part.start < m else None       # only the first m points lack neighbors
            X, Y, last = x[points], y[points], np.arange(m + 1)
            E, r = _exponential(X, X)
            E *= hps[0]
            A = r
            A += 1.0
            A *= E
            V = noise[points]
            if missing is not None:                                 # independent of the rest, and zero
                A[missing[:, :, None] | missing[:, None, :]] = 0.0
                E[missing[:, :, None] | missing[:, None, :]] = 0.0
                Y, V = np.where(missing, 0.0, Y), np.where(missing, 1.0, V)
            A[:, last, last] += V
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
            # W = 3 E G; for symmetric W, sum_ij W_ij (x_i - x_j)^2 = 2 sum_i w_i x_i^2 - 2 x^T W x, w = W 1
            X = X - X[:, -1:]
            WX = b[:, :, None] * (E @ (s[:, :, None] * X)) + s[:, :, None] * (E @ (b[:, :, None] * X))
            w = b * (E @ s[:, :, None])[..., 0] + s * (E @ b[:, :, None])[..., 0]
            of_scales = 6.0 * np.einsum("bid,bid->d", X, w[:, :, None] * X - WX)
            return value, np.concatenate([[c.sum() - of_noise], of_scales, [] if self.noise_known else [of_noise]])

        size = max(1, _BLOCK // (8 * (m + 1) ** 2))
        results = _map(work, _slices(0, min(m, n), size) + _slices(min(m, n), n, size))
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
        ``coarse_points`` points of the random order. The best result climbs on four times as many points each
        time, until all are used, by quasi-Newton steps that start from the curvature found before. The neighbors
        are chosen again whenever the length scales have moved; in between the objective is smooth.
        """
        bounds = self.get_hyperparameter_bounds() if hyperparameter_bounds is None \
            else np.array(hyperparameter_bounds, dtype=float)
        if bounds.shape != (len(self.hyperparameters), 2) or not np.all((bounds > 0) & (bounds[:, 1:] > bounds[:, :1])):
            raise ValueError("hyperparameter_bounds must be one row [lower, upper], 0 < lower < upper, "
                             "per hyperparameter.")
        bounds, n, D = np.log(bounds), len(self.y_data), self.x_data.shape[1]
        sizes = [n]
        while sizes[0] > 1.5 * coarse_points: sizes.insert(0, max(coarse_points, sizes[0] // 4))

        def evaluate(t, near):
            return self._evaluate(np.exp(t), near, gradient=True)

        def negative(t, near):
            value, slope = evaluate(t, near)
            return -value / len(near), -slope / len(near)

        def search(t):
            for _ in range(3):
                near = self._find_neighbors(np.exp(t), sizes[0], self.neighbors)
                found = minimize(negative, t, args=(near,), jac=True, method="L-BFGS-B", bounds=bounds,
                                 options={"maxiter": max_iter, "ftol": 1e-7, "gtol": 1e-6})
                moved = np.max(np.abs(found.x - t)[1:1 + D])
                t = found.x
                if moved < 0.05: break
            return found

        starts = [np.clip(np.log(self.hyperparameters), *bounds.T)]
        for factor in (0.15, 1.5):
            other = starts[0].copy()
            other[1:1 + D] = np.clip(np.log(factor * self._width()), *bounds[1:1 + D].T)
            starts.append(other)
        t = min((search(t) for t in starts), key=lambda found: found.fun).x
        near = self._find_neighbors(np.exp(t), sizes[0], self.neighbors)
        curvature = GridGP._curvature(lambda t: evaluate(t, near)[1], t, bounds)
        for before, size in zip(sizes[:1] + sizes, sizes):
            curvature = curvature * (size / before)
            for _ in range(5):
                near = self._find_neighbors(np.exp(t), size, self.neighbors)
                old = t
                t, curvature = GridGP._climb(lambda t: evaluate(t, near), t, curvature, bounds, max_iter)
                if np.max(np.abs(t - old)[1:1 + D]) < 0.05: break
            logger.debug("VecchiaGP training, {} points: hyperparameters {}", size, np.exp(t))
        self.set_hyperparameters(np.exp(t))
        return self.get_hyperparameters()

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
        self._set_data(x, y, v)

    # ---- posterior ---------------------------------------------------------------------------------------
    def _points(self, x_pred):
        x = np.asarray(x_pred, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.x_data.shape[1]:
            raise ValueError(f"x_pred must have shape (V, {self.x_data.shape[1]}).")
        return x

    def _predict(self, x):
        """Posterior mean and variance of f at every x, each from its own nearest data points."""
        D, n = x.shape[1], len(self.y_data)
        scales, m, mean = self.hyperparameters[1:1 + D], min(self.prediction_neighbors, n), self._mean()
        X, T, y = self.x_data / scales, x / scales, self.y_data - mean
        noise = self.noise_variances if self.noise_known else np.full(n, self.hyperparameters[-1])
        if n > _BRUTE and D < 6: near = cKDTree(X).query(T, k=np.arange(1, m + 1), workers=_threads())[1]
        else: near = _nearest(T, X, m)
        means, variances = np.empty(len(x)), np.empty(len(x))

        def work(part):
            c = near[part]
            E, r = _exponential(X[c], X[c])
            A = self.hyperparameters[0] * (1.0 + r) * E
            A[:, np.arange(m), np.arange(m)] += noise[c]
            E, r = _exponential(X[c], T[part][:, None, :])
            k = self.hyperparameters[0] * (1.0 + r) * E
            w = np.linalg.solve(A, k)[..., 0]
            means[part] = mean + np.sum(w * y[c], axis=1)
            variances[part] = self.hyperparameters[0] - np.sum(w * k[..., 0], axis=1)

        _map(work, _slices(0, len(x), max(1, 4 * _BLOCK // (8 * m ** 2))))
        return means, np.maximum(variances, 0.0)

    def posterior_mean(self, x_pred):
        """The posterior mean at x_pred, shape (V, D): a dict with "x" and "m(x)", shape (V)."""
        x = self._points(x_pred)
        return {"x": x, "m(x)": self._predict(x)[0]}


    def posterior_covariance(self, x_pred, variance_only=False, add_noise=False):
        """
        The posterior variances "v(x)", shape (V), and unless ``variance_only`` the covariance "S", (V, V), in a dict.

        For S the predictions are conditioned on each other as well: each on its nearest neighbors among the data
        and the x_pred before it. Its diagonal, then also "v(x)", differs a little from the variances alone.
        """
        x = self._points(x_pred)
        if variance_only: v, S = self._predict(x)[1], None
        else:
            S = self._joint_covariance(x)
            v = np.diagonal(S).copy()
        if add_noise:
            noise = np.mean(self.noise_variances) if self.noise_known else self.hyperparameters[-1]
            v = v + noise
            if S is not None: S = S + noise * np.eye(len(x))
        return {"x": x, "v(x)": v, "S": S}

    def _joint_covariance(self, x):
        """
        S = (I - W)^-1 diag(d) (I - W)^-T, from f(x_i) = sum_j W_ij f(x_j) + (terms in the data) + N(0, d_i), with j
        among the earlier x_pred only: positive semidefinite whatever the neighbors.
        """
        D, n, V = x.shape[1], len(self.y_data), len(x)
        scales, s2 = self.hyperparameters[1:1 + D], self.hyperparameters[0]
        noise = self.noise_variances if self.noise_known else np.full(n, self.hyperparameters[-1])
        # the x_pred count as data without noise, up to a little that keeps repeated points solvable
        noise = np.append(noise, np.full(V, 1e-10 * s2))
        X = np.concatenate([self.x_data, x]) / scales
        near = _nearest(X[n:], X, min(self.prediction_neighbors, n), n + np.arange(V))
        W, d = np.zeros((V, V)), np.empty(V)

        def work(i):
            c = near[i]
            E, r = _exponential(X[c][None], np.concatenate([X[c], X[n + i][None]])[None])
            A = s2 * ((1.0 + r) * E)[0]
            A, k = A[:, :-1], A[:, -1]
            A[np.arange(len(c)), np.arange(len(c))] += noise[c]
            w = np.linalg.solve(A, k)
            d[i] = max(s2 - w @ k, 0.0)
            W[i, c[c >= n] - n] = w[c >= n]

        _map(work, range(V))
        root = solve_triangular(np.eye(V) - W, np.diag(np.sqrt(d)), lower=True, unit_diagonal=True)
        return root @ root.T
