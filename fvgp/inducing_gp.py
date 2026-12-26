"""A Gaussian process for many points of a smooth function, in few or many dimensions.

The model is the sum of a function of all inputs and one function per input,

    f(x) = g(x) + sum_i f_i(x_i),
    k(x, x') = s exp(-|(x - x') / l|^2 / 2) + a / D sum_i exp(-((x_i - x'_i) / q_i)^2 / 2),

all with Gaussian kernels. Smooth functions hold little information per volume, so far fewer numbers than data points
describe them, and the work per data point can be fixed.

- **The functions f_i need no approximation.** On an interval a Gaussian kernel is a short sum of Chebyshev polynomials
  T, k_i(x, x') = T(x) C_i T(x')^T, up to round-off if there are enough of them. The polynomials at the data do not
  depend on the hyperparameters.
- **g is described by its values u at m inducing points Z**, with the variational bound of Titsias (2009,
  https://proceedings.mlr.press/v5/titsias09a.html). With Q = K_fu K_uu^-1 K_uf and the noise variances V,

      F = log N(y | 0, Q + T C T^T + V) - tr(V^-1 (K_ff - Q)) / 2   <=   log N(y | 0, K_ff + T C T^T + V).

  F is maximized instead of the likelihood. The trace is the price of what u does not say about g, so more
  inducing points never make F worse for the same hyperparameters, and F cannot be high because of an approximation.

**The algebra.** Write the covariance of the data as P P^T + V, P = [T E, K_fu L^-T], C = E E^T, K_uu = L L^T. With
W = V^-1, A = I + P^T W P and b = P^T W y, the weights z of the columns of P have the posterior N(A^-1 b, A^-1), and

    F = -1/2 [n log 2 pi - log|W| + log|A| + y^T W y - b^T A^-1 b] - 1/2 [s tr W - tr(L^-1 K_uf W K_fu L^-T)].

The data enter through sums over the points, [T, K_fu]^T W [T, K_fu, y], accumulated in blocks of rows, so K_fu never
has to be in memory at once. One evaluation costs O(n m (m + r D)), with r polynomials per input.

**The gradient.** With Q_z = A^-1 + z z^T, dF/dK_fu = W [y z_u^T - P Q_z[:, u] + P_u] L^-1 and
dF/dK_uu = -1/2 L^-T [P_u^T (the same)] L^-1. The derivative by C_i is t t^T / 2 - B / 2 with t = T_i^T W (y - P z) and
B = T_i^T (P P^T + V)^-1 T_i, which are small. From there the chain rule is one matrix product for all
length scales, as in :py:meth:`fvgp.smooth_kernels.StationaryKernel.contraction`.

Measurements and limits are in dev/smooth_functions.md. Functions that are not smooth, with jumps, kinks or noise-like
detail, need more inducing points than is practical: :py:class:`fvgp.VecchiaGP` is the model for those.
"""
from types import SimpleNamespace

import numpy as np
from loguru import logger
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from . import quasi_newton
from .vecchia_gp import VecchiaGP, _map, _slices, _SCREENING

_ROWS = 1000                    # rows per block
_STORED = 2 ** 31               # bytes of K_fu and P_u to keep between the bound and its gradient
_JITTER = 1e-8                  # added to K_uu / s
_COLUMNS = 640                  # polynomials in all, at most, unless that leaves fewer than _DEGREES[0] per input
_DEGREES = 16, 40               # polynomials per input, at least and at most


def _gaussian(x1, x2): return np.exp(-.5 * cdist(x1, x2, "sqeuclidean"))


class _Polynomials:
    """Chebyshev polynomials of degree 0 ... r - 1 of every input, scaled to [-1, 1] by the range of the data."""

    def __init__(self, x):
        self.D = x.shape[1]
        self.r = r = int(np.clip(_COLUMNS // self.D, *_DEGREES))
        low, high = x.min(0), x.max(0)
        self.center, self.half = .5 * (low + high), np.where(high > low, .5 * (high - low), 1.)
        angle = np.pi * (np.arange(r) + .5) / r
        self.nodes = np.cos(angle)
        self.squares = np.subtract.outer(self.nodes, self.nodes) ** 2
        self.transform = 2. / r * np.cos(np.outer(np.arange(r), angle))      # values at the nodes -> coefficients
        self.transform[0] *= .5

    def __call__(self, x):
        """(n, r D), the polynomials of one input after those of the other."""
        u = (x - self.center) / self.half
        T = np.empty((self.r, *u.shape))
        T[0], T[1] = 1., u
        for k in range(2, self.r): T[k] = 2. * u * T[k - 1] - T[k - 2]
        return T.transpose(1, 2, 0).reshape(len(x), self.D * self.r)

    def kernels(self, q, scale):
        """For every input: E with E E^T = scale C_i, and scale dC_i / d log q_i."""
        out = []
        for ratio in self.half / q:
            K = np.exp(-.5 * ratio ** 2 * self.squares)
            values, vectors = np.linalg.eigh(K)
            keep = values > 1e-12 * values[-1]
            out.append(SimpleNamespace(
                E=self.transform @ (vectors[:, keep] * np.sqrt(scale * values[keep])),
                outside=vectors[:, keep] * np.sqrt(scale / values[keep]),
                dC=scale * self.transform @ (K * ratio ** 2 * self.squares) @ self.transform.T, ratio=ratio))
        return out

    def features(self, x, kernels):
        """
        (n, sum of the columns of all E) with features(x) features(x')^T = k(x, x'), and what is left of the prior
        variance. Polynomials explode outside the range of the data. There the features are the projection on
        the values at the nodes, k(x, nodes) K^-1/2, the same functions inside.
        """
        T, blocks, u = self(x), [], (x - self.center) / self.half
        for i, k in enumerate(kernels):
            block = T[:, i * self.r:(i + 1) * self.r] @ k.E
            far = np.abs(u[:, i]) > 1. + 1e-9
            if far.any():
                block[far] = np.exp(-.5 * (k.ratio * np.subtract.outer(u[far, i], self.nodes)) ** 2) @ k.outside
            blocks.append(block)
        return np.column_stack(blocks)


MOVED = 0.7      # the inducing points are chosen again if a length scale has moved by more than that, in logarithm


class InducingGP(VecchiaGP):
    """
    Gaussian process regression for many points of a smooth function, on an ordinary computer.

    The kernel is a Gaussian kernel of all inputs plus one Gaussian kernel per input; the prior mean is a constant.
    The first part is described by its values at ``inducing_points`` positions (see the module), the others exactly. The
    time per training step grows linearly with the number of points.

    Made for smooth functions of 2 to some tens of inputs with thousands to hundreds of thousands of points. For rough
    ones use :py:class:`fvgp.VecchiaGP`; for up to a few thousand points ``GP(x, y, kernel_function="additive")``, a
    very similar model, needs no approximation.

    Parameters
    ----------
    x_data : np.ndarray
        Input positions of shape (n, D).
    y_data : np.ndarray
        Observations of shape (n) or (n, 1).
    init_hyperparameters : np.ndarray, optional
        [s, l_1, ..., l_D, a, q_1, ..., q_D, noise variance]: variance and length scales of the kernel of all inputs,
        variance and length scales of the sum over the inputs; without the last one if ``noise_variances`` is given.
        The default is a rough guess from the data, meant to be trained.
    noise_variances : np.ndarray, optional
        Known noise variances of shape (n). By default, one variance is a hyperparameter.
    inducing_points : int, optional
        The default is 500. The error falls and the time grows with it, linearly to quadratically.
    prior_mean : float, optional
        The constant prior mean. By default the average of ``y_data``, which follows new data.
    seed : int, optional
        Seed of the choice of the inducing points.

    Attributes
    ----------
    hyperparameters : np.ndarray
    """

    def __init__(self, x_data, y_data, init_hyperparameters=None, noise_variances=None, inducing_points=500,
                 prior_mean=None, seed=0):
        if inducing_points < 1: raise ValueError("At least one inducing point is needed.")
        self.inducing_points = int(inducing_points)
        self.noise_known = noise_variances is not None
        self.prior_mean = prior_mean
        self._rng = np.random.default_rng(seed)
        self._Z = None
        self._set_data(*self._check(x_data, y_data, noise_variances))
        variance, width = self._variance(), self._width()
        far = .5 * width * max(1., np.sqrt(len(width)) / 2.)    # distances grow with the square root of D
        guess = np.concatenate([[variance], far, [variance], .5 * width, [] if self.noise_known else [.05 * variance]])
        self.set_hyperparameters(guess if init_hyperparameters is None else init_hyperparameters)

    def _variance(self): return max(float(np.var(self.y_data)), 1e-12)

    def _set_data(self, x, y, v):
        super()._set_data(x, y, v)
        self._sums = None

    # ---- hyperparameters ---------------------------------------------------------------------------------
    def set_hyperparameters(self, hps):
        """Use these hyperparameters from now on."""
        hps = np.array(hps, dtype=float)
        if hps.shape != (2 * self.x_data.shape[1] + (2 if self.noise_known else 3),) or not np.all(hps > 0):
            raise ValueError("The hyperparameters are [s, l_1, ..., l_D, a, q_1, ..., q_D] and, unless noise_variances "
                             "were given, the noise variance; all positive.")
        self.hyperparameters = hps
        self._shared = None

    def get_hyperparameter_bounds(self):
        """The bounds ``train`` uses by default."""
        variance, width = self._variance(), self._width()
        amplitude = [[1e-4 * variance, 1e3 * variance]]
        # a polynomial of degree r cannot follow a function f_i that changes on a shorter scale
        shortest = 2. / np.clip(_COLUMNS // len(width), *_DEGREES)
        bounds = amplitude + [[1e-2 * w, 1e2 * w] for w in width] + amplitude + [[shortest * w, 1e2 * w] for w in width]
        return np.array(bounds + ([] if self.noise_known else [[1e-7 * variance, 10. * variance]]))

    # ---- likelihood --------------------------------------------------------------------------------------
    def _split(self, hps):
        D = self.x_data.shape[1]
        return hps[0], hps[1:D + 1], hps[D + 1], hps[D + 2:2 * D + 2]

    def _choose_inducing(self, hps, rows, m):
        """The centers of m clusters of the data ``rows``, with distances in units of the length scales, so that an
        input that does not matter does not use up points."""
        x = self.x_data[rows[:max(20 * m, 5000)]]
        lengths = self._split(hps)[1]
        x = np.unique(x, axis=0) / lengths
        x = x[self._rng.permutation(len(x))]
        Z = x[:m].copy()
        for _ in range(5 if len(x) > m else 0):
            nearest = np.concatenate(_map(lambda part: np.argmin(cdist(x[part], Z, "sqeuclidean"), axis=1),
                                          _slices(0, len(x), _ROWS)))
            count = np.bincount(nearest, minlength=m)
            total = np.stack([np.bincount(nearest, weights=column, minlength=m) for column in x.T], axis=1)
            Z[count > 0] = total[count > 0] / count[count > 0, None]
        return Z * lengths

    def _data_sums(self, rows):
        """What does not depend on the hyperparameters: the rows, their y - mean, weights (1 without known noise), and
        T^T W T and T^T W y."""
        x, y = self.x_data[rows], self.y_data[rows] - self._mean()
        w = 1. / self.noise_variances[rows] if self.noise_known else np.ones(len(rows))
        basis = _Polynomials(self.x_data)

        def work(part):
            T = basis(x[part])
            wT = w[part, None] * T
            return wT.T @ T, y[part] @ wT
        TT, Ty = (sum(terms) for terms in zip(*_map(work, _slices(0, len(x), _ROWS))))
        return SimpleNamespace(mean=self._mean(), x=x, y=y, w=w, basis=basis, TT=TT, Ty=Ty,
                               yy=float(y @ (w * y)), w_sum=float(w.sum()),
                               log_w=float(np.log(w).sum()))

    def _evaluate(self, hps, sums, Z, gradient=False, state=False):
        """The bound F and its gradient in log(hps); with ``state`` what predictions need."""
        # The blocks of rows run on all threads and BLAS on one. So does the algebra between them: for matrices this
        # small, waking numpy's and scipy's BLAS threads in turn took two thirds of the time.
        with threadpool_limits(limits=1, user_api="blas"):
            return self._evaluate_on_one_thread(hps, sums, Z, gradient, state)

    def _evaluate_on_one_thread(self, hps, sums, Z, gradient, state):
        s, l, a, q = self._split(hps)
        n, m, D, r = len(sums.y), len(Z), len(l), sums.basis.r
        tau = 1. if self.noise_known else 1. / hps[-1]              # W = tau diag(w)
        z = Z / l
        Kuu = s * (_gaussian(z, z) + _JITTER * np.eye(m))
        L = np.linalg.cholesky(Kuu)
        kernels = sums.basis.kernels(q, a / D)
        parts = _slices(0, n, _ROWS)
        keep = gradient and 16 * n * m <= _STORED

        # K_uu is close to singular, so K_fu L^-T has to be formed: from K_uf W K_fu it would drown in round-off
        def half(M): return solve_triangular(L, M, lower=True, check_finite=False)
        def back(M): return solve_triangular(L, M, lower=True, trans=1, check_finite=False)

        def blocks(part):
            K = s * _gaussian(sums.x[part] / l, z)
            return K, half(K.T).T

        def work(part):
            K, P = blocks(part)
            wP = sums.w[part, None] * P
            return sums.basis(sums.x[part]).T @ wP, wP.T @ P, sums.y[part] @ wP, (K, P) if keep else None
        *terms, stored = zip(*_map(work, parts))
        TP, PP, Py = (sum(term) for term in terms)

        ends = np.cumsum([0] + [k.E.shape[1] for k in kernels])
        R = ends[-1]

        def times_E(M): return np.column_stack([M[:, i * r:(i + 1) * r] @ k.E for i, k in enumerate(kernels)])

        T_P = tau * np.column_stack([times_E(sums.TT), TP])         # T^T W P
        N = np.empty((R + m, R + m))                                # P^T W P
        N[:R] = np.concatenate([k.E.T @ T_P[i * r:(i + 1) * r] for i, k in enumerate(kernels)])
        N[R:, :R] = N[:R, R:].T
        N[R:, R:] = tau * PP
        b = tau * np.concatenate([times_E(sums.Ty[None])[0], Py])
        factor = np.linalg.cholesky(N + np.eye(R + m))
        weights = cho_solve((factor, True), b, check_finite=False)
        trace = np.trace(N[R:, R:])
        rest = tau * s * (1. + _JITTER) * sums.w_sum - trace
        value = -.5 * (n * np.log(2. * np.pi) - sums.log_w - n * np.log(tau) + 2. * np.log(factor.diagonal()).sum() +
                       tau * sums.yy - b @ weights + rest)
        if state: return SimpleNamespace(L=L, z=z, kernels=kernels, factor=factor, weights=weights, basis=sums.basis)
        if not gradient: return value

        inverse = cho_solve((factor, True), np.eye(R + m), check_finite=False)
        Qz = inverse + np.outer(weights, weights)
        # dF/dK_fu = W (y z_u^T - T X - P_u Y) L^-1, and S = P_u^T dF/dP_u without the n rows
        X = np.concatenate([k.E @ Qz[ends[i]:ends[i + 1], R:] for i, k in enumerate(kernels)])
        Y = Qz[R:, R:] - np.eye(m)
        S = np.outer(b[R:], weights[R:]) - N[R:] @ Qz[:, R:] + N[R:, R:]
        dKuu = -.5 * back(back(S).T)
        dKuu = .5 * (dKuu + dKuu.T)

        def contract(G, left, right):
            """G holds dF/dK times K. For log s its sum, for log l_i the sum of G_jk (left_ji - right_ki)^2."""
            return np.append(G.sum(), left.T ** 2 @ G.sum(1) + right.T ** 2 @ G.sum(0) -
                             2. * np.einsum('ij,ij->j', left, G @ right))

        def work_back(number):
            part = parts[number]
            K, P = stored[number] if keep else blocks(part)
            G = np.multiply.outer(sums.y[part], weights[R:]) - sums.basis(sums.x[part]) @ X - P @ Y
            G = back(G.T).T
            G *= tau * sums.w[part, None]
            G *= K
            return contract(G, sums.x[part] / l, z)
        slope = sum(_map(work_back, range(len(parts)))) + contract(dKuu * Kuu, z, z)
        slope[0] -= .5 * tau * s * (1. + _JITTER) * sums.w_sum
        of_a, of_q = 0., np.empty(D)
        t = tau * sums.Ty - T_P @ weights
        back_T = solve_triangular(factor, T_P.T, lower=True, check_finite=False)
        for i, k in enumerate(kernels):
            rows = slice(i * r, (i + 1) * r)
            dC = .5 * (np.outer(t[rows], t[rows]) - tau * sums.TT[rows, rows] + back_T[:, rows].T @ back_T[:, rows])
            of_a += np.sum((dC @ k.E) * k.E)
            of_q[i] = np.sum(dC * k.dC)
        slope = np.concatenate([slope, [of_a], of_q])
        if not self.noise_known:
            # d/d log(tau) of F for fixed P, with b, N and the trace proportional to tau
            of_tau = .5 * (n - np.sum(inverse * N) - tau * sums.yy + 2. * b @ weights - weights @ N @ weights - rest)
            slope = np.append(slope, -of_tau)
        return value, slope

    def _all(self):
        if self._sums is None or self._sums.mean != self._mean():
            self._sums = self._data_sums(np.arange(len(self.y_data)))
        return self._sums

    def _inducing(self):
        """The inducing points in use: chosen for the present data at first use, or by ``train``."""
        if self._Z is None:
            m = min(self.inducing_points, len(self._order))
            self._Z = self._choose_inducing(self.hyperparameters, self._order, m)
        return self._Z

    def log_likelihood(self, hyperparameters=None):
        """The lower bound of the log marginal likelihood that training maximizes."""
        hps = self.hyperparameters if hyperparameters is None else np.asarray(hyperparameters, dtype=float)
        return float(self._evaluate(hps, self._all(), self._inducing()))

    def log_likelihood_gradient(self, hyperparameters=None):
        """Its gradient with respect to the hyperparameters, for fixed inducing points."""
        hps = self.hyperparameters if hyperparameters is None else np.asarray(hyperparameters, dtype=float)
        return self._evaluate(hps, self._all(), self._inducing(), gradient=True)[1] / hps

    def train(self, hyperparameter_bounds=None, max_iter=100, coarse_points=4000):
        """
        Maximize the bound of the log marginal likelihood over the logarithms of the hyperparameters. Returns them.

        L-BFGS-B starts from the current hyperparameters and from shorter length scales, on a quarter of
        ``coarse_points`` random points with fewer inducing points. The better result climbs on with ``coarse_points``
        points and then with all, by quasi-Newton steps that start from the curvature found before. The
        inducing points are chosen again in between, for the length scales found. After appends of less than a fifth
        of the data only the last steps are done, from the last optimum.
        """
        bounds = self.get_hyperparameter_bounds() if hyperparameter_bounds is None \
            else np.array(hyperparameter_bounds, dtype=float)
        if bounds.shape != (len(self.hyperparameters), 2) or not np.all((bounds > 0) & (bounds[:, 1:] > bounds[:, :1])):
            raise ValueError("hyperparameter_bounds must be one row [lower, upper], 0 < lower < upper, "
                             "per hyperparameter.")
        bounds, n, D = np.log(bounds), len(self.y_data), self.x_data.shape[1]
        negligible = 0.01 * len(bounds)             # far less than the likelihood leaves open: see GP._negligible_gain

        def evaluate(t, sums, Z):
            # K_uu can fail to factor where the length scales are far too long: a step the optimizers take back
            try: return self._evaluate(np.exp(t), sums, Z, gradient=True)
            except np.linalg.LinAlgError: return -1e12, np.zeros(len(t))

        def part(size):
            rows = self._order[:size]
            return self._data_sums(rows), lambda t: self._choose_inducing(np.exp(t), rows, min(self.inducing_points, 200, size))

        def search(t, iterations):
            def negative(t):
                value, slope = evaluate(t, sums, Z)
                return -value / size, -slope / size
            Z = inducing(t)
            return minimize(negative, t, jac=True, method="L-BFGS-B", bounds=bounds,
                            options={"maxiter": iterations, "ftol": 1e-6, "gtol": 1e-5, "maxcor": 20})

        t, resume = np.clip(np.log(self.hyperparameters), *bounds.T), self._resumed(hyperparameter_bounds)
        if resume is None:
            short = t.copy()
            short[np.r_[1:D + 1, D + 2:2 * D + 2]] -= np.log(3.)
            size = min(n, coarse_points, max(coarse_points // 4, 500))
            sums, inducing = part(size)
            # a few steps tell which start is the best, and only that one goes on
            t = min((search(t, min(max_iter, _SCREENING)) for t in (t, np.clip(short, *bounds.T))), key=lambda f: f.fun).x
            t = search(t, max_iter).x
            Z = inducing(t)                      # for these length scales, and the curvature there
            curvature = quasi_newton.curvature(lambda t: evaluate(t, sums, Z)[1], t, bounds)
        else: size, curvature = resume.points, resume.curvature
        if n > 1.5 * coarse_points and coarse_points > 1.5 * size:              # nearer first, at a lower price
            sums, _ = part(coarse_points)       # with all the inducing points, on which the best length scales depend
            Z = self._choose_inducing(np.exp(t), self._order[:coarse_points], self.inducing_points)
            t, _, curvature = quasi_newton.climb(lambda t: evaluate(t, sums, Z), t, curvature * (coarse_points / size),
                                                 bounds, max_iter, gain=negligible)
            size = coarse_points
        curvature, sums = curvature * (n / size), self._all()
        for _ in range(3):
            old, Z = t, self._choose_inducing(np.exp(t), self._order, min(self.inducing_points, n))
            t, _, curvature = quasi_newton.climb(lambda t: evaluate(t, sums, Z), t, curvature, bounds, max_iter, gain=negligible)
            if np.max(np.abs(t - old)[1:D + 1]) < MOVED: break
        logger.debug("InducingGP training, {} points: hyperparameters {}", n, np.exp(t))
        self.set_hyperparameters(np.exp(t))
        self._Z = Z
        self._trained = quasi_newton.trained_state(self.hyperparameters, curvature, n, resume)
        return self.get_hyperparameters()

    # ---- data --------------------------------------------------------------------------------------------
    def update_gp_data(self, x_new, y_new, noise_variances_new=None, append=True):
        """Append data, or replace it with ``append=False``. The hyperparameters stay, and with ``append`` the inducing
        points; ``train`` chooses new ones."""
        super().update_gp_data(x_new, y_new, noise_variances_new, append=append)
        if not append: self._Z = None

    # ---- posterior ---------------------------------------------------------------------------------------
    def _state(self):
        if self._shared is None or self._shared[0] != self._mean():
            self._shared = self._mean(), self._evaluate(self.hyperparameters, self._all(), self._inducing(), state=True)
        return self._shared[1]

    def _features(self, x):
        """P(x), (V, columns), with P(x) P(x')^T what the model's features say about the prior covariance."""
        state = self._state()
        s, l, _, _ = self._split(self.hyperparameters)
        K = s * _gaussian(x / l, state.z)
        return np.column_stack([state.basis.features(x, state.kernels),
                                solve_triangular(state.L, K.T, lower=True, check_finite=False).T])

    def _prior(self, x1, x2):
        s, l, a, q = self._split(self.hyperparameters)
        K = s * _gaussian(x1 / l, x2 / l)
        for i in range(len(q)): K += a / len(q) * _gaussian(x1[:, [i]] / q[i], x2[:, [i]] / q[i])
        return K

    def _predict(self, x, neighbors=None):
        """Posterior mean and variance of f at every x."""
        mean, variance, rest = self._predict_parts(x)
        return mean, variance + rest

    def _at_data(self): return self._predict_parts(self.x_data)

    def _predict_parts(self, x):
        """Posterior mean and variance of the features' part of f, and the prior variance that the features leave out."""
        state, mean = self._state(), self._mean()
        total = self.hyperparameters[0] + self._split(self.hyperparameters)[2]

        def work(part):
            P = self._features(x[part])
            half = solve_triangular(state.factor, P.T, lower=True, check_finite=False)
            rest = np.maximum(total - np.einsum('ij,ij->i', P, P), 0.)
            return mean + P @ state.weights, np.einsum('ij,ij->j', half, half), rest
        if len(x) == 0: return np.empty(0), np.empty(0), np.empty(0)
        return tuple(np.concatenate(part) for part in zip(*_map(work, _slices(0, len(x), _ROWS))))

    def posterior_mean(self, x_pred):
        """The posterior mean at x_pred, shape (V, D): a dict with "x" and "m(x)", shape (V)."""
        x, state = self._points(x_pred), self._state()
        found = _map(lambda part: self._features(x[part]) @ state.weights, _slices(0, len(x), _ROWS)) or [np.empty(0)]
        return {"x": x, "m(x)": self._mean() + np.concatenate(found)}

    def _covariance(self, x1, x2):
        """The posterior covariance between two sets of points: that of the features, and the rest of the prior."""
        factor, P1, P2 = self._state().factor, self._features(x1), self._features(x2)
        def half(P): return solve_triangular(factor, P.T, lower=True, check_finite=False)
        return self._prior(x1, x2) - P1 @ P2.T + half(P1).T @ half(P2)

    def _joint_covariance(self, x, variances):
        S = self._covariance(x, x)
        S = .5 * (S + S.T)
        S[np.diag_indices(len(x))] = variances
        return S

    def posterior_blocks(self, x_ref, x_pred):
        """
        The joint posterior of f at M reference points and at each of V points, without the covariances
        between these V: what lookahead acquisition functions need.

        Returns the mean (M) and covariance (M, M) at ``x_ref``, the mean (V) and variance (V) at ``x_pred``, and the
        covariance (M, V) between them.
        """
        x_ref, x = self._points(x_ref), self._points(x_pred)
        (reference, variances_ref), (means, variances) = self._predict(x_ref), self._predict(x)
        return reference, self._joint_covariance(x_ref, variances_ref), means, variances, self._covariance(x_ref, x)
