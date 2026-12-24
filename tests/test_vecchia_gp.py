"""fvgp.vecchia_gp: exact when every point is a neighbor, and close to the exact GP when few are."""
import numpy as np
import pytest

import fvgp.vecchia_gp as vecchia_gp
from fvgp import GP, VecchiaGP
from fvgp.vecchia_gp import _earlier_neighbors, _nearest, matern32

HPS = np.array([1.3, 0.4, 0.8, 2.0, 0.02])


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3)) * [1.0, 2.0, 1.0]
    L = np.linalg.cholesky(matern32(x, x, HPS) + 1e-9 * np.eye(n))
    return x, L @ rng.standard_normal(n) + np.sqrt(HPS[-1]) * rng.standard_normal(n), \
        rng.random((40, 3)) * [1.0, 2.0, 1.0]


def _dense(x, y, xp, hps=HPS, noise=None):
    """Mean and covariance of the exact posterior, for the prior mean mean(y)."""
    K = matern32(x, x, hps) + np.diag(np.full(len(x), hps[-1]) if noise is None else noise)
    k = matern32(x, xp, hps)
    solved = np.linalg.solve(K, k)
    return y.mean() + solved.T @ (y - y.mean()), matern32(xp, xp, hps) - k.T @ solved


@pytest.mark.parametrize("threads", ["1", "2"])
def test_all_neighbors_give_the_exact_gp(threads, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", threads)
    x, y, xp = _data(150)
    noise = np.random.default_rng(1).uniform(0.01, 0.1, 150)
    exact = GP(x, y, HPS[:4], kernel_function="matern", noise_variances=noise)
    gp = VecchiaGP(x, y, HPS[:4], noise_variances=noise, neighbors=149, prediction_neighbors=150)
    assert np.isclose(gp.log_likelihood(), exact.log_likelihood(), rtol=1e-10)
    assert np.allclose(gp.log_likelihood_gradient(), -exact.marginal_likelihood.neg_log_likelihood_gradient(),
                       rtol=1e-6)
    mean, S = _dense(x, y, xp, noise=noise)
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], mean, atol=1e-9)
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], exact.posterior_mean(xp)["m(x)"], atol=1e-9)
    alone = gp.posterior_covariance(xp, variance_only=True)
    assert alone["S"] is None and np.allclose(alone["v(x)"], np.diag(S), atol=1e-9)
    noisy = gp.posterior_covariance(xp, variance_only=True, add_noise=True)["v(x)"]
    assert np.allclose(noisy - alone["v(x)"], noise.mean())


def test_gradient_matches_differences():
    x, y, _ = _data()
    gp = VecchiaGP(x, y, HPS, neighbors=10)
    near = gp._find_neighbors(HPS, len(x), 10)
    slope = gp._evaluate(HPS, near, gradient=True)[1]
    for i, step in enumerate(1e-5 * np.eye(5)):
        up, down = (gp._evaluate(HPS * np.exp(s), near)[0] for s in (step, -step))
        assert np.isclose(slope[i], (up - down) / 2e-5, rtol=1e-6)
    assert np.allclose(gp.log_likelihood_gradient(), gp.log_likelihood_gradient(HPS))
    assert np.allclose(gp.log_likelihood_gradient() * HPS, slope)


def test_converges_with_the_neighbors():
    x, y, xp = _data(1000)
    mean, S = _dense(x, y, xp)
    sd, errors = np.sqrt(np.diag(S)), []
    K = matern32(x, x, HPS) + HPS[-1] * np.eye(1000)
    r = y - y.mean()
    exact = -0.5 * (r @ np.linalg.solve(K, r) + np.linalg.slogdet(K)[1] + 1000 * np.log(2 * np.pi))
    for m in (5, 20, 80):
        gp = VecchiaGP(x, y, HPS, neighbors=m, prediction_neighbors=m)
        errors.append([abs(gp.log_likelihood() - exact),
                       np.max(np.abs(gp.posterior_mean(xp)["m(x)"] - mean) / sd),
                       np.max(np.abs(np.sqrt(gp.posterior_covariance(xp, variance_only=True)["v(x)"]) / sd - 1))])
    assert np.all(np.diff(np.array(errors), axis=0) < 0)
    assert errors[-1][0] < 2.0 and errors[-1][1] < 0.3 and errors[-1][2] < 0.05


def test_joint_covariance():
    x, y, xp = _data(400)
    S = _dense(x, y, xp)[1]
    gp = VecchiaGP(x, y, HPS, prediction_neighbors=150)
    found = gp.posterior_covariance(xp)
    scale = np.sqrt(np.outer(np.diag(S), np.diag(S)))
    assert np.max(np.abs(found["S"] - S) / scale) < 0.1
    assert np.array_equal(found["v(x)"], np.diag(found["S"]))
    noisy = gp.posterior_covariance(xp, add_noise=True)
    assert np.allclose(noisy["S"] - found["S"], HPS[-1] * np.eye(len(xp)))
    assert np.allclose(noisy["v(x)"], np.diag(noisy["S"]))
    # repeated points, few neighbors: still a covariance matrix, and the copies move together
    twice = VecchiaGP(x, y, HPS, prediction_neighbors=8).posterior_covariance(np.concatenate([xp, xp]))["S"]
    assert np.linalg.eigvalsh(twice)[0] > -1e-10
    assert np.allclose(np.diag(twice[:40, 40:]), np.diag(twice[:40, :40]), rtol=1e-4)


@pytest.mark.parametrize("clustered", [False, True])
def test_neighbor_search(monkeypatch, clustered):
    rng = np.random.default_rng(0)
    x = rng.random((700, 3))
    # the first half far away: the later points find most of their neighbors among later ones, and ask again
    if clustered: x[:350] += 5.0
    order = np.sort(np.argsort(np.where(np.tril(np.ones((700, 700)), -1) > 0,
                                        ((x[:, None] - x[None]) ** 2).sum(-1), np.inf), axis=1)[:, :12], axis=1)
    monkeypatch.setattr(vecchia_gp, "_BRUTE", 100)
    near = _earlier_neighbors(x, 12)
    assert np.array_equal(np.sort(near[12:], axis=1), order[12:])
    for i in range(12): assert sorted(near[i][near[i] >= 0]) == list(range(i))
    assert np.array_equal(_nearest(x[:5], x[:3], 3), np.tile(np.arange(3), (5, 1)))
    # the k-d tree and all distances give the same predictions
    y = np.sin(5 * x[:, 0])
    tree = VecchiaGP(x, y, HPS, prediction_neighbors=30).posterior_mean(x[:50] + 0.01)["m(x)"]
    monkeypatch.setattr(vecchia_gp, "_BRUTE", 10 ** 6)
    assert np.allclose(tree, VecchiaGP(x, y, HPS, prediction_neighbors=30).posterior_mean(x[:50] + 0.01)["m(x)"])


def test_training_finds_the_maximum_and_the_truth():
    x, y, _ = _data(2000, seed=3)
    gp = VecchiaGP(x, y, neighbors=20)
    found = gp.train(coarse_points=400)
    assert np.array_equal(found, gp.get_hyperparameters())
    assert np.all(np.abs(np.log(found[1:4] / HPS[1:4])) < 0.7) and abs(np.log(found[4] / HPS[4])) < 0.3
    assert np.all(np.abs(gp.log_likelihood_gradient() * found) < 10.0)
    assert gp.log_likelihood() >= gp.log_likelihood(HPS)
    bounds = np.array([[0.1, 10], [0.3, 0.31], [0.1, 2], [0.1, 9], [1e-4, 1]])
    assert 0.3 <= gp.train(bounds)[1] <= 0.31 + 1e-12
    with pytest.raises(ValueError, match="one row"): gp.train(bounds[:2])


def test_an_input_that_does_nothing_is_ignored():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.random((600, 2)), np.zeros(600)])      # the last one does not even vary
    y = np.sin(6 * x[:, 0]) + 0.05 * rng.standard_normal(600)
    _, *scales, noise = VecchiaGP(x, y).train()
    assert scales[1] > 5 * scales[0]
    assert 0.5 < noise / 0.05 ** 2 < 1.5


def test_updating_the_data():
    x, y, xp = _data()
    noise = np.full(300, 0.02)
    whole = VecchiaGP(x, y, HPS[:4], noise_variances=noise, neighbors=299, prediction_neighbors=300)
    gp = VecchiaGP(x[:200], y[:200], HPS[:4], noise_variances=noise[:200], neighbors=299, prediction_neighbors=300)
    gp.log_likelihood()
    gp.update_gp_data(x[200:], y[200:], noise[200:])
    assert np.isclose(gp.log_likelihood(), whole.log_likelihood(), rtol=1e-10)
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], whole.posterior_mean(xp)["m(x)"])
    gp.update_gp_data(x[:100], y[:100], noise[:100], append=False)
    assert len(gp.y_data) == len(gp.noise_variances) == 100
    with pytest.raises(ValueError, match="exactly if"): gp.update_gp_data(x, y)
    with pytest.raises(ValueError, match="another number"): gp.update_gp_data(x[:, :2], y, noise)
    learned = VecchiaGP(x[:200], y[:200], HPS)
    learned.update_gp_data(x[200:], y[200:])
    assert len(learned.y_data) == 300


def test_prior_mean():
    x, y, _ = _data()
    far = np.full((1, 3), 1e3)
    assert np.isclose(VecchiaGP(x, y, HPS).posterior_mean(far)["m(x)"][0], y.mean())
    gp = VecchiaGP(x, y + 5, HPS, prior_mean=5.0)
    assert np.isclose(gp.posterior_mean(far)["m(x)"][0], 5.0)
    assert np.isclose(gp.log_likelihood(), VecchiaGP(x, y, HPS, prior_mean=0.0).log_likelihood())


def test_rejects_bad_input():
    x, y, _ = _data(50)
    with pytest.raises(ValueError, match="shape"): VecchiaGP(x[0], y)
    with pytest.raises(ValueError, match="y_data"): VecchiaGP(x, y[:-1])
    with pytest.raises(ValueError, match="positive numbers"): VecchiaGP(x, y, noise_variances=-np.ones(50))
    with pytest.raises(ValueError, match="NaN"): VecchiaGP(x, np.full(50, np.nan))
    with pytest.raises(ValueError, match="neighbor"): VecchiaGP(x, y, neighbors=0)
    with pytest.raises(ValueError, match="hyperparameters"): VecchiaGP(x, y, HPS[:4])
    gp = VecchiaGP(x, y[:, None], HPS)
    with pytest.raises(ValueError, match="shape"): gp.posterior_mean(x[:, :2])
    one = VecchiaGP(x[:1], y[:1], HPS)
    assert np.isfinite(one.log_likelihood()) and np.isclose(one.posterior_mean(x[:1])["m(x)"][0], y[0])
