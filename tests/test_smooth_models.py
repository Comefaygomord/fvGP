"""fvgp.smooth_kernels and fvgp.inducing_gp: against the formulas, and against the exact GP."""
import pickle

import numpy as np
import pytest

import fvgp.inducing_gp as inducing_gp
from fvgp import GP, InducingGP
from fvgp.smooth_kernels import NAMED, AdditiveKernel, StationaryKernel, _GaussianOfOneInput

rng = np.random.default_rng(0)
x = rng.random((300, 3)) * [1., 2., 5.] + [0., 100., 0.]
y = np.sin(3. * x[:, 0]) + (x[:, 1] - 100.) * x[:, 0] + .1 * rng.standard_normal(300)
HPS = np.array([1.3, .6, 1.5, 6., .8, .4, 1.1, 3.])              # s, l, a, q


def _formula(x1, x2, h, name):
    difference = x1[:, None] - x2[None]
    D = x1.shape[1]
    d2 = np.sum((difference / h[1:D + 1]) ** 2, axis=2)
    if name == "rbf": return h[0] * np.exp(-d2 / 2)
    r = np.sqrt(5. * d2)
    k = h[0] * (1. + r + r ** 2 / 3.) * np.exp(-r)
    if name == "additive": k = k + h[D + 1] / D * np.exp(-(difference / h[D + 2:2 * D + 2]) ** 2 / 2).sum(2)
    return k


@pytest.mark.parametrize("name", NAMED)
def test_kernels_are_their_formulas(name):
    kernel = NAMED[name]()
    h = HPS[:kernel.n_hyperparameters(3)]
    assert np.allclose(kernel(x, x, h), _formula(x, x, h, name), rtol=0, atol=1e-10)
    assert np.allclose(kernel(x[:20], x, h), _formula(x[:20], x, h, name), rtol=0, atol=1e-10)
    # the gradient against differences; a hyperparameter that is not the kernel's gets 0
    G = rng.standard_normal((300, 300))
    G += G.T
    gradient = kernel.contraction(x, np.append(h, .1), G)
    for i, step in enumerate(1e-5 * np.eye(len(h))):
        change = np.sum(G * (kernel(x, x, h * np.exp(step)) - kernel(x, x, h * np.exp(-step)))) / 2e-5 / h[i]
        assert np.isclose(gradient[i], change, rtol=1e-5, atol=1e-4)
    assert gradient[-1] == 0.
    with pytest.raises(ValueError, match="hyperparameters"): kernel(x, x, h[:-1])


@pytest.mark.parametrize("q", [100., 3., 1., .3, .05])
def test_polynomials_reproduce_the_gaussian_kernel(q):
    part = _GaussianOfOneInput(x[:, 2], q)
    square = np.subtract.outer(x[:, 2], x[:, 2]) ** 2
    exact = np.exp(-square / (2. * q ** 2))
    B = part.factor()
    assert np.abs(B @ B.T - exact).max() < 1e-12
    G = np.random.default_rng(0).standard_normal((300, 300)) / 300.
    value, slope = part.contraction(part.T.T @ G @ part.T)
    assert np.isclose(value, np.sum(G * exact), atol=1e-11)
    assert np.isclose(slope * q, np.sum(G * exact * square) / q ** 2, atol=1e-11)


@pytest.mark.parametrize("name", ["matern52", "rbf", "additive"])
def test_the_kernel_on_fixed_points_is_the_kernel(name):
    kernel = NAMED[name]()
    rng, V = np.random.default_rng(1), np.full(300, .1)
    A = rng.standard_normal((300, 300))
    G, points = A + A.T, kernel.on_points(x)
    for scale in (1., .5, 2.):          # its memory is used again
        h = np.append(scale * kernel.default_hyperparameters(x, y), .1)
        L = np.tril(points.factor(h, V))
        assert np.allclose(L @ L.T, kernel(x, x, h) + np.diag(V), atol=1e-10)
        assert points.evaluated_at(h)
        assert np.allclose(points.contraction(h, np.triu(G)), kernel.contraction(x, h, G), rtol=1e-8, atol=1e-8)
        assert not points.evaluated_at(h)


def test_a_constant_input_is_no_problem():
    flat = np.column_stack([x[:, 0], np.ones(300)])
    kernel = AdditiveKernel()
    h = kernel.default_hyperparameters(flat, y)
    assert np.allclose(kernel(flat, flat, h), _formula(flat, flat, h, "additive"), atol=1e-10)
    assert np.all(kernel.default_bounds(flat, y)[:, 0] > 0)


@pytest.mark.parametrize("name", NAMED)
def test_gp_by_name(name):
    gp = GP(x, y, kernel_function=name)
    assert len(gp.hyperparameters) == NAMED[name]().n_hyperparameters(3) + 1     # and the noise
    bounds = gp._get_default_hyperparameter_bounds()
    assert np.all((gp.hyperparameters >= bounds[:, 0]) & (gp.hyperparameters <= bounds[:, 1]))
    before = gp.log_likelihood()
    gp.train(n_restarts=1)
    assert gp.log_likelihood() > before + 10.
    assert .005 < gp.hyperparameters[-1] < .02                                   # the true one is 0.01
    # known noise and hyperparameters of the user
    known = GP(x, y, HPS[:NAMED[name]().n_hyperparameters(3)], noise_variances=np.full(300, .01), kernel_function=name)
    K = _formula(x, x, known.hyperparameters, name) + .01 * np.eye(300)
    mean = y.mean() + _formula(x[:5] + .01, x, known.hyperparameters, name) @ np.linalg.solve(K, y - y.mean())
    assert np.allclose(known.posterior_mean(x[:5] + .01)["m(x)"], mean, atol=1e-6)
    pickle.loads(pickle.dumps(gp)).posterior_mean(x[:3])


def test_names_that_do_not_fit():
    with pytest.raises(ValueError, match="array of inputs"): GP(["a", "b"], np.ones(2), kernel_function="rbf")
    with pytest.raises(ValueError, match="gp2Scale"): GP(x, y, kernel_function="additive", gp2Scale=True)
    with pytest.raises(ValueError, match="nu"): StationaryKernel(1.5)


# ---- InducingGP --------------------------------------------------------------------------------------------
NOISE = rng.uniform(.005, .02, 300)
OUTSIDE = np.vstack([x[:10] + .01, [[2., 103., 9.], [-1., 99., 0.]]])


def _exact(gp, xp, noise):
    """Likelihood, mean and covariance of the GP that the approximation stands for."""
    K, k = gp._prior(gp.x_data, gp.x_data) + np.diag(noise), gp._prior(xp, gp.x_data)
    r = gp.y_data - gp.y_data.mean()
    return -.5 * (r @ np.linalg.solve(K, r) + np.linalg.slogdet(2. * np.pi * K)[1]), \
        gp.y_data.mean() + k @ np.linalg.solve(K, r), gp._prior(xp, xp) - k @ np.linalg.solve(K, k.T)


@pytest.mark.parametrize("known", [False, True])
def test_all_points_inducing_give_the_exact_gp(known):
    h = HPS if known else np.append(HPS, .01)
    gp = InducingGP(x, y, h, noise_variances=NOISE if known else None, inducing_points=300)
    value, mean, S = _exact(gp, OUTSIDE, NOISE if known else np.full(300, .01))
    assert np.isclose(gp.log_likelihood(), value, rtol=0, atol=1e-2)
    assert np.allclose(gp.posterior_mean(OUTSIDE)["m(x)"], mean, atol=1e-3)
    found = gp.posterior_covariance(OUTSIDE)
    assert np.allclose(found["S"], S, atol=1e-5) and np.allclose(found["v(x)"], np.diag(S), atol=1e-5)
    noisy = gp.posterior_covariance(OUTSIDE, variance_only=True, add_noise=True)["v(x)"]
    assert np.allclose(noisy - found["v(x)"], NOISE.mean() if known else .01)
    reference, Sr, means, variances, cross = gp.posterior_blocks(OUTSIDE[:4], OUTSIDE[4:])
    assert np.allclose(np.append(reference, means), mean, atol=1e-3)
    assert np.allclose(Sr, S[:4, :4], atol=1e-5) and np.allclose(cross, S[:4, 4:], atol=1e-5)
    assert np.allclose(variances, np.diag(S)[4:], atol=1e-5)


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("stored", [0, 2 ** 31])
def test_inducing_gradient_and_bound(known, stored, monkeypatch):
    monkeypatch.setattr(inducing_gp, "_STORED", stored)
    monkeypatch.setattr(inducing_gp, "_ROWS", 70)
    h = HPS if known else np.append(HPS, .01)
    gp = InducingGP(x, y, h, noise_variances=NOISE if known else None, inducing_points=20)
    assert gp.log_likelihood() < _exact(gp, x[:1], NOISE if known else np.full(300, .01))[0]
    gradient = gp.log_likelihood_gradient()
    assert np.allclose(gradient, gp.log_likelihood_gradient(h))
    for i, step in enumerate(1e-5 * np.eye(len(h))):
        change = gp.log_likelihood(h * np.exp(step)) - gp.log_likelihood(h * np.exp(-step))
        assert np.isclose(gradient[i] * h[i], change / 2e-5, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("n", [300, 3000])
def test_inducing_training_and_data(n):
    X = rng.random((n, 4))
    f = np.sin(4. * X[:, 0]) + X[:, 1] * X[:, 2]
    gp = InducingGP(X, f + .1 * rng.standard_normal(n), inducing_points=60)
    before = gp.log_likelihood()
    gp.train(coarse_points=1000)
    assert gp.log_likelihood() > before + 10.
    assert .005 < gp.hyperparameters[-1] < .02
    assert np.sqrt(np.mean((gp.posterior_mean(X)["m(x)"] - f) ** 2)) < 2. / np.sqrt(n)
    bounds = gp.get_hyperparameter_bounds()
    assert np.all(gp.train(hyperparameter_bounds=bounds, max_iter=1) > 0)
    again = pickle.loads(pickle.dumps(gp))
    assert np.array_equal(again.posterior_mean(X[:5])["m(x)"], gp.posterior_mean(X[:5])["m(x)"])
    # more data, then another prior mean, then other data
    gp.update_gp_data(X[:5], f[:5])
    fresh = InducingGP(gp.x_data, gp.y_data, gp.hyperparameters)
    fresh._Z = gp._Z
    assert np.allclose(gp.posterior_mean(X[:9])["m(x)"], fresh.posterior_mean(X[:9])["m(x)"])
    old = gp.posterior_mean(X[:9])["m(x)"]
    gp.log_likelihood()
    gp.prior_mean = 5.
    assert not np.array_equal(gp.posterior_mean(X[:9])["m(x)"], old)
    gp.update_gp_data(X[:20], f[:20], append=False)
    assert len(gp.y_data) == 20 and np.all(np.isfinite(gp.posterior_mean(X[:9])["m(x)"]))


def test_inducing_refuses():
    gp = InducingGP(x, y, inducing_points=10)
    assert len(gp.posterior_mean(np.empty((0, 3)))["m(x)"]) == 0
    assert len(gp.posterior_covariance(np.empty((0, 3)), variance_only=True)["v(x)"]) == 0
    assert gp.posterior_blocks(x[:4], np.empty((0, 3)))[-1].shape == (4, 0)
    with pytest.raises(ValueError, match="inducing point"): InducingGP(x, y, inducing_points=0)
    with pytest.raises(ValueError, match="all positive"): gp.set_hyperparameters(HPS)
    with pytest.raises(ValueError, match="lower, upper"): gp.train(hyperparameter_bounds=np.ones((9, 2)))
    # a step where K_uu cannot be factored is taken back, not an error
    sums, seen = gp._evaluate, []

    def fails_once(*arguments, **options):
        seen.append(1)
        if len(seen) == 3: raise np.linalg.LinAlgError
        return sums(*arguments, **options)
    gp._evaluate = fails_once
    gp.train(max_iter=5)
    assert np.all(np.isfinite(gp.hyperparameters))
