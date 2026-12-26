"""Leaving out one observation at a time, and the weak prior for training with few points."""
import numpy as np
import pytest

from fvgp import GP, InducingGP, VecchiaGP
from fvgp.kernels import matern_kernel_diff1
from fvgp.tabular import TabularKernel
from fvgp.weak_prior import WeakPrior, ranges

pytestmark = pytest.mark.filterwarnings("ignore")


def _data(n=40, D=2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, D))
    return x, np.sin(5 * x[:, 0]) + x[:, 1] + 0.1 * rng.standard_normal(n)


# ---- leave one out -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["Chol", "CholInv", "Inv"])
def test_formula_is_a_gp_without_the_point(mode):
    x, y = _data()
    noise, hps = np.linspace(0.01, 0.05, 40), np.array([1.2, 0.5, 0.8])
    def mean(x, hps): return 0.3 * x[:, 0]                      # one that does not depend on the data
    def build(rows, **kwargs):
        return GP(x[rows], y[rows], hps, noise_variances=noise[rows], prior_mean_function=mean, **kwargs)
    found = build(np.arange(40), linalg_mode=mode).leave_one_out()
    assert found["m(x)"].shape == found["v(x)"].shape == (40,)
    for i in (0, 17, 39):
        gp = build(np.delete(np.arange(40), i))
        assert np.isclose(found["m(x)"][i], gp.posterior_mean(x[[i]])["m(x)"][0])
        assert np.isclose(found["v(x)"][i], gp.posterior_covariance(x[[i]])["v(x)"][0] + noise[i])


def test_several_outputs_and_other_modes():
    x, y = _data()
    hps, noise = np.array([1.2, 0.5, 0.8]), np.full(40, 0.01)
    def zero(x, hps): return np.zeros(len(x))
    both = GP(x, np.stack([y, y ** 2], 1), hps, noise_variances=noise, prior_mean_function=zero).leave_one_out()
    one = GP(x, y ** 2, hps, noise_variances=noise, prior_mean_function=zero).leave_one_out()
    assert both["m(x)"].shape == both["v(x)"].shape == (40, 2)
    assert np.allclose(both["m(x)"][:, 1], one["m(x)"]) and np.allclose(both["v(x)"][:, 1], one["v(x)"])
    with pytest.raises(NotImplementedError, match="sparseLU"):
        GP(x, y, hps, noise_variances=noise, linalg_mode="sparseLU").leave_one_out()


@pytest.mark.parametrize("known", [False, True])
def test_vecchia_with_all_neighbors_is_exact(known):
    x, y = _data()
    noise = np.full(40, 0.02)
    hps = np.array([1.2, 0.5, 0.8] + ([] if known else [0.02]))
    found = VecchiaGP(x, y, hps, noise_variances=noise if known else None, neighbors=40).leave_one_out()

    def kernel(x1, x2, h):
        d = np.sqrt((((x1[:, None] - x2[None]) / h[1:3]) ** 2).sum(-1))
        return h[0] * matern_kernel_diff1(d, 1.)
    dense = GP(x, y, hps[:3], noise_variances=noise, kernel_function=kernel,
               prior_mean_function=lambda x, h: np.full(len(x), y.mean())).leave_one_out()
    assert np.allclose(found["m(x)"], dense["m(x)"], atol=1e-6) and np.allclose(found["v(x)"], dense["v(x)"], atol=1e-6)


def test_inducing_points_leave_out_what_a_new_model_does_not_know():
    x, y = _data(300)
    gp = InducingGP(x, y, inducing_points=60)
    gp.train()
    found = gp.leave_one_out()
    i, rows = 7, np.delete(np.arange(300), 7)
    gp_less = InducingGP(x[rows], y[rows], gp.hyperparameters, inducing_points=60)
    gp_less._Z = gp._Z
    assert np.isclose(found["m(x)"][i], gp_less.posterior_mean(x[[i]])["m(x)"][0], atol=2e-3)        # the mean of y differs
    assert np.isclose(found["v(x)"][i], gp_less.posterior_covariance(x[[i]], add_noise=True)["v(x)"][0], rtol=1e-3)
    assert gp._predict(np.empty((0, 2)))[0].shape == (0,)


# ---- the weak prior ----------------------------------------------------------------------------------------
def test_prior_and_its_gradient():
    prior = WeakPrior(np.array([np.nan, 0.5, 2.0, np.nan]))
    for hps in (np.array([1.0, 0.1, 9.0, 3.0]), np.array([1.0, 0.9, 0.2, 3.0])):
        steps = 1e-6 * np.eye(4)
        numeric = [(prior(hps + e) - prior(hps - e)) / 2e-6 for e in steps]
        assert np.allclose(prior.gradient(hps), numeric, atol=1e-6)
    assert prior(np.array([5.0, 0.5, 2.0, 7.0])) == 0.0                     # the top; the other hyperparameters do not count
    short, long = np.array([1.0, 0.05, 2.0, 1.0]), np.array([1.0, 5.0, 2.0, 1.0])
    assert prior(short) > 3 * prior(long)
    assert np.allclose(prior.shorter(short), [1.0, 0.05 / 3, 2.0 / 3, 1.0])
    assert np.array_equal(ranges(np.array([[0.0, 1.0], [3.0, 1.0]])), [3.0, 1.0])


@pytest.mark.parametrize("kernel", [None, "additive", "matern52", "tabular"])
def test_training_maximizes_likelihood_times_prior(kernel):
    x, y = _data(60)
    gp = GP(x, y, kernel_function=kernel)
    np.random.seed(0)
    gp.train(weak_prior=True)
    prior, best = gp._prior_for_few_points(), gp.hyperparameters
    assert len(prior.scales) == {None: 2, "additive": 4, "matern52": 2, "tabular": 8}[kernel]
    assert gp._trained.weak_prior

    def objective(h): return gp.log_likelihood(h) - prior(h)
    if kernel != "tabular":                                                 # that one stops after some iterations
        for i in range(len(best)):
            for factor in (0.9, 1.1): assert objective(best * np.where(np.arange(len(best)) == i, factor, 1.0)) < objective(best) + 0.02
    np.random.seed(0)
    gp.train(weak_prior=False)
    assert not gp._trained.weak_prior


def test_the_prior_is_for_few_points_and_known_kernels():
    x, y = _data(520)
    gp = GP(x, y)
    gp.weak_prior = True
    gp.train()
    assert not gp._trained.weak_prior                                       # from 501 points on the data decide
    points = GP(x[:30], y[:30], np.ones(2), kernel_function=lambda a, b, h: h[0] * np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / h[1]))
    points.weak_prior = True
    assert points._typical_length_scales() is None
    points.train(hyperparameter_bounds=np.array([[0.1, 10.0], [0.1, 10.0]]))
    assert not points._trained.weak_prior


def test_nearly_no_noise_in_a_table_with_repeated_lines():
    rng = np.random.default_rng(0)
    x = np.repeat(rng.random((20, 2)), 2, axis=0)
    y = x[:, 0]
    bounds = GP(x, y, kernel_function="tabular")._get_default_hyperparameter_bounds()
    assert np.isclose(bounds[-1, 0], 1e-4 * np.var(y)) and TabularKernel.SUBSET_MIN_POINTS < 1000


def test_what_the_tabular_kernel_goes_on_from(monkeypatch):
    """Not from a result with the prior, nor from far fewer points; else with a curvature taken from a few points."""
    monkeypatch.setattr("fvgp.gp._SUBSET_MIN_POINTS", 100)
    monkeypatch.setattr("fvgp.gp._SUBSET_POINTS", 50)
    x, y = _data(200)
    def train(n, before=None, prior=False):
        gp = GP(x[:n], y[:n], kernel_function="tabular", init_hyperparameters=None if before is None else before.hyperparameters)
        if before is not None: gp._resume(before)
        gp.train(weak_prior=prior)
        return gp
    few = train(60, prior=True)._trained
    assert few.weak_prior and few.curvature is None
    begun = train(120, few)._trained
    assert np.array_equal(begun.start, few.start) and begun.curvature is None        # from the beginning, 35 iterations
    gp = train(200, begun)
    assert gp._trained.curvature is not None
    assert gp.log_likelihood() > train(200).log_likelihood() - 5.0
    # with few points, without the prior: one more search, from the same start
    again = GP(x[:70], y[:70], kernel_function="tabular", init_hyperparameters=begun.hyperparameters)
    begun.points = 60
    again._resume(begun)
    again.train()
    assert np.array_equal(again._trained.start, begun.start)


def test_with_few_points_another_result_is_one_more_start():
    x, y = _data(80)
    first = GP(x[:60], y[:60])
    first.train()
    gp = GP(x, y, init_hyperparameters=first.hyperparameters)
    gp._resume(first._trained)
    gp.train()
    fresh = GP(x, y)
    fresh.train()
    assert gp.log_likelihood() > fresh.log_likelihood() - 0.1
