"""fvgp.grid_gp: the algebra against dense matrices on the same grid, the model against the exact kernel."""
import numpy as np
import pytest

import fvgp.grid_gp as grid_gp
from fvgp import GP
from fvgp.grid_gp import GridGP, choose_gp, grid_sizes, matern1, _OFFSETS

HPS = np.array([1.3, 0.25, 0.6, 0.01])


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2)) * [1.0, 2.0]
    L = np.linalg.cholesky(matern1(x, x, HPS) + 1e-9 * np.eye(n))
    return x, L @ rng.standard_normal(n) + 0.1 * rng.standard_normal(n), rng.random((60, 2)) * [1.0, 2.0]


def _dense(stencil, N):
    A, node = np.zeros((N * N, N * N)), np.arange(N * N)
    for k, (di, dj) in enumerate(_OFFSETS):
        i, j = node // N + di, node % N + dj
        inside = (i < N) & (j < N) & (j >= 0)
        assert np.all(stencil[k][~inside] == 0)
        A[node[inside], (i * N + j)[inside]] = A[(i * N + j)[inside], node[inside]] = stencil[k][inside]
    return A


def _interpolation(grid, x):
    A = np.zeros((len(x), grid.N ** 2))
    node, a = grid.locate(x)
    for ak, shift in zip(a, grid.corners()): A[np.arange(len(x)), node + shift] = ak
    return A


@pytest.mark.parametrize("N, threads", [(30, "1"), (46, "3"), (78, "2")])
def test_dissection_is_the_dense_factorization(N, threads, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", threads)
    monkeypatch.setattr(grid_gp, "_TILE", 40)           # several tiles in the large pieces
    size = next(s for s in grid_sizes() if s >= N)
    rng = np.random.default_rng(1)
    stencil = rng.uniform(-1, 0.5, (len(_OFFSETS), size * size))
    stencil[0] = 13.0
    i, j = np.divmod(np.arange(size * size), size)
    for k, (di, dj) in enumerate(_OFFSETS): stencil[k][(i + di >= size) | (j + dj >= size) | (j + dj < 0)] = 0
    A = _dense(stencil, size)
    factor = grid_gp._Dissection(size).factor(stencil)
    assert np.isclose(factor.logdet, np.linalg.slogdet(A)[1], rtol=1e-12)
    b = rng.standard_normal((size * size, 2))
    assert np.allclose(A @ factor.solve(b), b, atol=1e-10)
    inverse = np.linalg.inv(A)
    for k, (di, dj) in enumerate(_OFFSETS):
        inside = np.flatnonzero((i + di < size) & (j + dj < size) & (j + dj >= 0))
        assert np.allclose(factor.inverse_stencil()[k][inside], inverse[inside, inside + di * size + dj], atol=1e-12)


@pytest.mark.parametrize("known_noise", [False, True])
def test_likelihood_and_posterior_are_those_of_the_dense_gp_on_the_grid(known_noise):
    x, y, xp = _data()
    v = np.random.default_rng(2).uniform(0.005, 0.02, len(y)) if known_noise else np.full(len(y), HPS[3])
    hps = HPS[:3] if known_noise else HPS
    gp = GridGP(x, y, hps, noise_variances=v if known_noise else None, nodes=30)
    grid, scale = gp._data(30).grid, gp._current()["scale"]
    ax, ay = HPS[1] ** 2 / 2, HPS[2] ** 2 / 2
    five = np.zeros((len(_OFFSETS), 900))
    five[:3] = [(c + ax * p + ay * q).ravel() for c, p, q in zip(grid.mass_matrix, grid.gx, grid.gy)]
    K = _dense(five, 30)
    prior = np.linalg.inv(K @ np.diag(1 / grid.c.ravel()) @ K / scale)
    A, B = _interpolation(grid, x), _interpolation(grid, xp)
    KV = A @ prior @ A.T + np.diag(v)
    mean = np.average(y, weights=1 / v)
    r = y - mean
    expected = -0.5 * (r @ np.linalg.solve(KV, r) + np.linalg.slogdet(KV)[1] + len(y) * np.log(2 * np.pi))
    assert np.isclose(gp.log_likelihood(), expected, rtol=1e-9)
    assert np.isclose(gp.log_likelihood(hps), expected, rtol=1e-9)
    cross = B @ prior @ A.T
    S = B @ prior @ B.T - cross @ np.linalg.solve(KV, cross.T)
    # what the grid cannot show: f(xp) - B f(nodes), under the exact kernel
    nodes = np.stack(np.meshgrid(*grid.nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    Kpn = matern1(xp, nodes, HPS)
    S = S + matern1(xp, xp, HPS) - Kpn @ B.T - B @ Kpn.T + B @ matern1(nodes, nodes, HPS) @ B.T
    posterior = gp.posterior_covariance(xp)
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], mean + cross @ np.linalg.solve(KV, r), atol=1e-8)
    assert np.allclose(posterior["S"], S, atol=1e-9)
    assert np.allclose(posterior["v(x)"], np.diag(S), atol=1e-9)
    noisy = gp.posterior_covariance(xp, add_noise=True)
    noise = v.mean() if known_noise else HPS[3]
    assert np.allclose(noisy["S"], posterior["S"] + noise * np.eye(len(xp)))
    assert np.allclose(gp.posterior_covariance(xp, variance_only=True, add_noise=True)["v(x)"], noisy["v(x)"])
    assert gp.posterior_covariance(xp, variance_only=True)["S"] is None

    slope = gp.log_likelihood_gradient()
    for i, h in enumerate(hps):
        e = np.zeros(len(hps))
        e[i] = 1e-4 * h
        difference = (gp.log_likelihood(hps + e) - gp.log_likelihood(hps - e)) / (2e-4 * h)
        assert np.isclose(slope[i], difference, rtol=1e-5, atol=1e-3)


def test_converges_to_the_exact_matern_gp():
    x, y, xp = _data(800)
    xp[:10, 0] = 0.0                                    # the edge of the data, where the padding matters
    exact = GP(x, y, HPS[:3], kernel_function=matern1, noise_variances=np.full(len(y), HPS[3]))
    m, sd = exact.posterior_mean(xp)["m(x)"], np.sqrt(exact.posterior_covariance(xp)["v(x)"])
    errors = []
    for nodes in (62, 126, 254):
        gp = GridGP(x, y, HPS, nodes=nodes)
        errors.append([abs(gp.log_likelihood() - exact.log_likelihood()),
                       np.max(np.abs(gp.posterior_mean(xp)["m(x)"] - m) / sd),
                       np.max(np.abs(np.sqrt(gp.posterior_covariance(xp, variance_only=True)["v(x)"]) / sd - 1))])
    assert np.all(np.diff(np.array(errors)[:, 1:], axis=0) < 0)
    assert errors[-1][0] < 0.5 and errors[-1][1] < 0.05 and errors[-1][2] < 0.06


def test_training_finds_the_maximum_and_the_truth():
    x, y, _ = _data(3000, seed=3)
    gp = GridGP(x, y, nodes=126)
    found = gp.train()
    assert np.array_equal(found, gp.get_hyperparameters())
    assert np.all(np.abs(np.log(found[1:3] / HPS[1:3])) < 0.7) and abs(np.log(found[3] / HPS[3])) < 0.2
    assert np.all(np.abs(gp.log_likelihood_gradient() * found) < 3.0)
    assert gp.log_likelihood() >= gp.log_likelihood(HPS)
    bounds = np.array([[0.1, 10], [0.3, 0.31], [0.1, 2], [1e-4, 1]])
    assert 0.3 <= gp.train(bounds)[1] <= 0.31 + 1e-12
    with pytest.raises(ValueError, match="one row"): gp.train(bounds[:2])


def test_climb_backs_off_and_gives_up():
    bounds = np.array([[-5.0, 5.0]])
    # a quadratic whose curvature is badly underestimated: the first steps overshoot
    t, _ = GridGP._climb(lambda t: (-50 * t[0] ** 2, -100 * t), np.array([1.0]), np.array([[1.0]]), bounds, 50)
    assert abs(t[0]) < 0.05
    # a gradient that promises what the function does not hold
    t, _ = GridGP._climb(lambda t: (-t[0], np.ones(1)), np.array([1.0]), np.eye(1), bounds, 50)
    assert t[0] == 1.0


def test_too_coarse_a_grid_warns():
    rng = np.random.default_rng(0)
    x = rng.random((3000, 2))
    y = np.sin(60 * x[:, 0]) * np.sin(60 * x[:, 1])
    with pytest.warns(UserWarning, match="More `nodes`"): GridGP(x, y, nodes=30).train()


def test_intervals_hold_at_low_noise():
    rng = np.random.default_rng(5)
    x = rng.random((3000, 2))
    f = np.linalg.cholesky(matern1(x, x, [1, .2, .2]) + 1e-10 * np.eye(3000)) @ rng.standard_normal(3000)
    gp = GridGP(x[:2500], f[:2500] + 1e-3 * rng.standard_normal(2500), nodes=62)
    with pytest.warns(UserWarning, match="More `nodes`"): gp.train()
    v = gp.posterior_covariance(x[2500:], variance_only=True)["v(x)"]
    held = np.mean(np.abs(gp.posterior_mean(x[2500:])["m(x)"] - f[2500:]) < 1.96 * np.sqrt(v))
    assert held > 0.9
    assert gp.hyperparameters[3] > 1e-5                 # training counts the detail as noise


def test_appending_equals_starting_over():
    x, y, xp = _data()
    domain = [[0, 1], [0, 2]]
    whole = GridGP(x, y, HPS, nodes=62, domain=domain)
    gp = GridGP(x[:300], y[:300], HPS, nodes=62, domain=domain)
    gp.log_likelihood()
    gp.update_gp_data(x[300:], y[300:])
    assert np.isclose(gp.log_likelihood(), whole.log_likelihood(), rtol=1e-10)
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], whole.posterior_mean(xp)["m(x)"])
    gp.update_gp_data(x[:300], y[:300], append=False)
    assert len(gp.y_data) == 300
    assert np.isclose(gp.log_likelihood(), GridGP(x[:300], y[:300], HPS, nodes=62, domain=domain).log_likelihood())
    with pytest.warns(UserWarning, match="outside the domain"): gp.update_gp_data([[1.1, 1.0]], [0.0])
    with pytest.raises(ValueError, match="exactly if"): gp.update_gp_data(x, y, np.ones(len(y)))


def test_rejects_bad_input():
    x, y, _ = _data(50)
    for bad in (x[:, :1], x[0]):
        with pytest.raises(ValueError, match="shape"): GridGP(bad, y)
    with pytest.raises(ValueError, match="y_data"): GridGP(x, y[:-1])
    with pytest.raises(ValueError, match="positive numbers"): GridGP(x, y, noise_variances=-np.ones(50))
    with pytest.raises(ValueError, match="NaN"): GridGP(x, np.full(50, np.nan))
    with pytest.raises(ValueError, match="nodes"): GridGP(x, y, nodes=5000)
    with pytest.raises(ValueError, match="width"): GridGP(x * [1, 0], y)
    with pytest.raises(ValueError, match="hyperparameters"): GridGP(x, y, HPS[:3])
    gp = GridGP(x, y[:, None], HPS, nodes=30)
    with pytest.raises(ValueError, match="far from the data"): gp.posterior_mean([[1e3, 0.0]])
    with pytest.raises(ValueError, match="shape"): gp.posterior_mean([0.5, 0.5])


def test_choose_gp(monkeypatch):
    monkeypatch.setattr(grid_gp, "GRID_MIN_POINTS", 100)
    x, y, _ = _data(150)
    v = np.full(150, 0.01)
    assert isinstance(choose_gp(x, y), GridGP)
    assert isinstance(choose_gp(x, y[:, None]), GridGP)
    assert choose_gp(x, y, noise_variances=v).noise_known
    with pytest.warns(UserWarning):                     # GP says that it starts from default hyperparameters
        for gp in (choose_gp(x[:100], y[:100], v[:100]), choose_gp(x, y, v, kernel_function="matern"),
                   choose_gp(x[:, :1], y, v), choose_gp(x, np.stack([y, y], axis=1), v)):
            assert isinstance(gp, GP)
    points = [tuple(p) for p in x]
    assert isinstance(choose_gp(points, y, v, init_hyperparameters=np.ones(1),
                                kernel_function=lambda a, b, h: h[0] * np.eye(len(a), len(b))), GP)


def test_gp_names_grid_gp_when_it_switches_to_sle_in_2d():
    x, y, _ = _data(150)
    for points, named in ((x, True), (x[:, :1], False)):
        with pytest.warns(UserWarning, match="SLE kernel") as caught:
            GP(points, y, noise_variances=np.full(150, 0.01), args={"sle_auto_min_points": 149})
        assert any("GridGP" in str(w.message) for w in caught) == named
