"""The tabular kernel: its formula, its gradient, how it follows the data, and that it does what it is for."""
import copy
import pickle

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata

from fvgp import GP, choose_model
from fvgp.tabular import GROWTH, TabularKernel, _distances


def _table(n, seed=0):
    """A skewed column, one with four values, one far from the origin that does nothing; y has a step."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.exp(2.0 * rng.standard_normal(n)), rng.integers(0, 4, n), 1e5 + rng.random(n)])
    f = np.sin(2.0 * np.log(x[:, 0])) + 2.0 * (x[:, 1] > 1)
    return x, f + 0.05 * rng.standard_normal(n), f


def _hyperparameters(kernel, x, y, seed=1):
    h = kernel.default_hyperparameters(x, y)
    return h * np.random.default_rng(seed).uniform(0.5, 1.5, len(h))


def test_formula():
    x, y, _ = _table(60)
    kernel = TabularKernel().for_data(x)
    scores = np.column_stack([norm.ppf((rankdata(column) - 0.5) / len(x)) for column in x.T])
    z = np.column_stack([x, scores])
    assert np.allclose(kernel.features(x), z)
    h = _hyperparameters(kernel, x, y)
    smooth, rough = (cdist(z / lengths, z / lengths) for lengths in (h[1:7], h[8:]))
    expected = h[0] * (1 + np.sqrt(3) * smooth) * np.exp(-np.sqrt(3) * smooth) + h[7] * np.exp(-rough)
    assert np.allclose(kernel(x, x, h), expected, atol=1e-9)
    assert np.allclose(kernel(x[:7], x, h), expected[:7], atol=1e-9)


def test_close_points_have_exact_distances():
    x = np.random.default_rng(0).random((50, 3)) + 1e3
    x[1], x[3] = x[0], x[2] + 1e-7
    assert np.allclose(_distances(x, x), cdist(x, x), rtol=1e-6, atol=0.0)
    assert np.allclose(_distances(x[:4], x), cdist(x[:4], x), rtol=1e-6, atol=0.0)


def test_gradient_with_repeated_points():
    x, y, _ = _table(80)
    x[1] = x[0]
    gp = GP(x, y, kernel_function="tabular")
    h = np.append(_hyperparameters(gp.prior.kernel, x, y), 0.05)
    value, gradient = gp.marginal_likelihood.neg_log_likelihood, gp.marginal_likelihood.neg_log_likelihood_gradient(h)
    steps = 1e-5 * np.diag(h)
    assert np.allclose(gradient * h, [(value(h + s) - value(h - s)) / 2e-5 for s in steps], rtol=1e-5, atol=1e-5)


def test_ranks_do_not_see_a_monotone_transformation():
    x, y, _ = _table(50)
    logarithm = np.column_stack([np.log(x[:, 0]), x[:, 1:]])
    a, b = (TabularKernel().for_data(points).features(points) for points in (x, logarithm))
    assert np.allclose(a[:, 3:], b[:, 3:])


def test_the_ranks_follow_the_data():
    x, y, _ = _table(100)
    kernel = TabularKernel().for_data(x)
    assert kernel.for_data(x) is kernel and kernel.for_data(np.vstack([x, x[:5]])) is kernel
    for other in (x[:50], x[::-1], np.vstack([x, x[:30]])): assert kernel.for_data(other) is not kernel

    more = round((GROWTH - 1.0) * 100)
    x_new, y_new, _ = _table(more + 1, seed=5)
    gp = GP(x, y, kernel_function="tabular")
    first, h = gp.prior.kernel, gp.hyperparameters
    gp.update_gp_data(x_new[:more], y_new[:more])
    assert gp.prior.kernel is first
    assert np.allclose(gp.K, first(gp.x_data, gp.x_data, h))
    gp.update_gp_data(x_new[more:], y_new[more:])
    assert gp.prior.kernel is not first
    again = GP(gp.x_data, gp.y_data, h, kernel_function=gp.prior.kernel)
    assert np.allclose(gp.posterior_mean(x[:5])["m(x)"], again.posterior_mean(x[:5])["m(x)"])


@pytest.mark.parametrize("subset", [False, True])
def test_better_than_the_default_kernel_on_a_table(subset, monkeypatch):
    if subset: monkeypatch.setattr(TabularKernel, "SUBSET_MIN_POINTS", 200)
    x, y, _ = _table(240)
    x_test, y_test, f_test = _table(400, seed=9)
    np.random.seed(0)
    error = {}
    for kernel in ("matern", "tabular"):
        gp = GP(x, y, kernel_function=kernel)
        gp.train()
        error[kernel] = np.sqrt(np.mean((gp.posterior_mean(x_test)["m(x)"] - f_test) ** 2))
    assert error["tabular"] < 0.7 * error["matern"]
    sd = np.sqrt(gp.posterior_covariance(x_test, variance_only=True, add_noise=True)["v(x)"])
    assert 0.85 < np.mean(np.abs(gp.posterior_mean(x_test)["m(x)"] - y_test) < 1.96 * sd) <= 1.0


def test_choose_model_finds_it():
    x, y, _ = _table(240)
    np.random.seed(0)
    choice = choose_model(x, y)
    assert choice.model.name == "tabular" and choice.scores["tabular"] > choice.scores["gp"]


def test_copies_outputs_and_constant_columns():
    x, y, _ = _table(60)
    x[:, 2] = 3.0
    gp = GP(x, np.column_stack([y, -y]), kernel_function="tabular")
    gp.train(max_iter=3, n_restarts=2)
    mean = gp.posterior_mean(x[:4] + 0.1)["m(x)"]
    assert mean.shape == (4, 2) and np.all(np.isfinite(mean))
    for other in (copy.deepcopy(gp), pickle.loads(pickle.dumps(gp))):
        assert np.allclose(other.posterior_mean(x[:4] + 0.1)["m(x)"], mean)


def test_what_it_refuses():
    x, y, _ = _table(20)
    with pytest.raises(ValueError, match="gp2Scale"): GP(x, y, kernel_function="tabular", gp2Scale=True)
    with pytest.raises(ValueError, match="tabular"): GP(["a", "b"], np.ones(2), np.ones(4), kernel_function="tabular")
    with pytest.raises(ValueError, match="tabular"):
        GP(x, np.column_stack([y, y]), kernel_function="tabular", multi_task_mode="cartesian")
    with pytest.raises(ValueError, match="for_data"): TabularKernel()(x, x, np.ones(14))
    with pytest.raises(IndexError, match="14"): TabularKernel().for_data(x)(x, x, np.ones(5))


def test_on_the_gpu():
    """The GPU factors, the kernel and its gradient stay on the host. pytorch's CPU device stands in for a GPU."""
    pytest.importorskip("torch")
    x, y, _ = _table(600)
    h = GP(x, y, kernel_function="tabular").hyperparameters
    cpu = GP(x, y, kernel_function="tabular", init_hyperparameters=h)
    for precision in ("mixed", "double"):
        gpu = GP(x, y, kernel_function="tabular", init_hyperparameters=h, compute_device="gpu",
                 args={"GPU_engine": "torch", "GPU_device": "cpu", "GPU_precision": precision})
        trial = 1.1 * h
        assert np.isclose(gpu.log_likelihood(trial), cpu.log_likelihood(trial), atol=1e-2)
        assert np.allclose(gpu.marginal_likelihood.neg_log_likelihood_gradient(trial),
                           cpu.marginal_likelihood.neg_log_likelihood_gradient(trial), rtol=1e-3, atol=1e-2)
        assert np.allclose(gpu.posterior_mean(x[:9])["m(x)"], cpu.posterior_mean(x[:9])["m(x)"], atol=1e-5)


def test_the_kernel_on_fixed_points_is_the_kernel():
    x, y, _ = _table(90)
    x[1], x[3] = x[0], x[2] + 1e-9
    kernel, V = TabularKernel().for_data(x), np.full(90, 0.1)
    A = np.random.default_rng(0).standard_normal((90, 90))
    G, points = A + A.T, kernel.on_points(x)
    for seed in range(2):               # its memory is used again
        h = np.append(_hyperparameters(kernel, x, y, seed), 0.1)
        L = np.tril(points.factor(h, V))
        assert np.allclose(L @ L.T, kernel(x, x, h) + np.diag(V), atol=1e-9)
        assert points.evaluated_at(h)
        assert np.allclose(points.contraction(h, np.triu(G)), kernel.contraction(x, h, G), rtol=1e-7, atol=1e-7)
        assert not points.evaluated_at(h)
