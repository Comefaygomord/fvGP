"""Mixed precision on the GPU (fvgp.gp_mixed) against float64 on the CPU. PyTorch on the CPU stands in for the GPU."""
import copy
import pickle

import numpy as np
import pytest

from fvgp import GP, gp_mixed, kernels
from fvgp.gp_mixed import DefaultKernelMatrix, HostMatrix, MixedDerivative, MixedFactor, NotAccurate
from fvgp.gp_training import GPtraining

pytest.importorskip("torch")
ON_CPU = {"GPU_engine": "torch", "GPU_device": "cpu"}
N = 300


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    """Every branch of the recursions with few points."""
    for name, value in dict(MIN_POINTS=100, BLOCK=16, CHUNK=48, ROWS=70).items(): monkeypatch.setattr(gp_mixed, name, value)


def _data(D=3, n=N):
    rng = np.random.default_rng(0)
    x = rng.random((n, D))
    return x, np.cos(3 * x).sum(1) + 0.1 * rng.standard_normal(n), rng.random((9, D))


def _own_kernel(x1, x2, h):
    return kernels.matern_anisotropic_diff1(x1, x2, h)


def _matrices(x, hps, V):
    return (DefaultKernelMatrix(x, hps, V, "torch", ON_CPU),
            HostMatrix(kernels.matern_anisotropic_diff1(x, x, hps), V, "torch", ON_CPU))


# the last two cannot be factored in float32 without the pivots
@pytest.mark.parametrize("hps, noise", [([1., .3, .3, .3], .05), ([1., .1, .1, .1], 1e-6),
                                        ([262., 12., 12.6, 11.7], .01), ([1e4, 30., 30., 30.], .01)])
def test_as_accurate_as_float64(hps, noise):
    x, y, x_pred = _data()
    hps, V = np.array(hps), noise * (1.0 + x[:, 0])
    K = kernels.matern_anisotropic_diff1(x, x, hps)
    KV, B = K + np.diag(V), np.column_stack([y - y.mean(), np.zeros(N)])
    L = np.linalg.cholesky(KV)
    solution, inverse = np.linalg.solve(KV, B), np.linalg.inv(KV)
    k = kernels.matern_anisotropic_diff1(x, x_pred, hps)
    W = np.linalg.solve(L, k)
    exact = kernels.matern_anisotropic_diff1_contraction(x, hps, inverse - solution @ solution.T / 2)
    dV = np.linspace(0.0, 1.0, N)
    rounding = 8 * np.finfo(np.float32).eps * hps[0]   # k^T (K+V)^-1 k is not refined
    for matrix in _matrices(x, hps, V):
        factor = MixedFactor(matrix)
        np.testing.assert_allclose(factor.solve(B), solution, atol=1e-6 * np.abs(solution).max())
        assert abs(factor.logdet() - 2.0 * np.log(np.diag(L)).sum()) < 1e-3
        np.testing.assert_allclose(factor.quadratic(k), W.T @ W, atol=rounding)
        np.testing.assert_allclose(factor.quadratic_diagonal(k), (W * W).sum(0), atol=rounding)
        derivative = MixedDerivative(factor, solution)
        G = derivative.host_G
        assert G is derivative.host_G
        np.testing.assert_allclose(G, inverse - solution @ solution.T / 2, atol=1e-4 * np.abs(inverse).max())
        for d in (dV, np.diag(dV)):
            assert np.isclose(derivative.noise_gradient(d), G.diagonal() @ dV, rtol=1e-5)
        assert derivative.noise_gradient(np.zeros(N)) == 0.0
        if isinstance(matrix, DefaultKernelMatrix):
            assert np.abs((derivative.default_kernel_gradient(x, hps) - exact) * hps).max() < 1e-3 * N


def test_the_pivots_are_what_makes_it_work():
    x, _, _ = _data()
    hps, V = np.array([1e4, 30., 30., 30.]), np.full(N, 1e-3)
    K = kernels.matern_anisotropic_diff1(x, x, hps) + np.diag(V)
    with pytest.raises(np.linalg.LinAlgError): np.linalg.cholesky(K.astype(np.float32))
    factor = MixedFactor(DefaultKernelMatrix(x, hps, V, "torch", ON_CPU))
    assert abs(factor.logdet() - np.linalg.slogdet(K)[1]) < 1e-3


def test_nothing_is_read_before_it_is_written(monkeypatch):
    """Memory of the GPU that was in use before can hold NaN."""
    import torch
    x, y, _ = _data()
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: empty(*a, **k).fill_(float("nan")))
    factor = MixedFactor(DefaultKernelMatrix(x, np.array([1., .5, .5, .5]), np.full(N, 0.01), "torch", ON_CPU))
    solution = factor.solve(y[:, None])
    derivative = MixedDerivative(factor, solution)
    results = (solution, factor.logdet(), derivative.host_G, derivative.default_kernel_gradient(x, np.ones(4)))
    assert all(np.all(np.isfinite(result)) for result in results)


def test_pivots_stop_when_nothing_is_left():
    K = np.ones((5, 5))
    assert gp_mixed._pivots(lambda j: K[j], np.ones(5), 4) == [0]


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("columns", [1, 2])
def test_a_gp_in_mixed_precision_is_the_gp(own, columns):
    x, y, x_pred = _data()
    y = y if columns == 1 else np.column_stack([y, y ** 2])
    settings = dict(noise_variances=np.full(N, 0.02), init_hyperparameters=np.array([1.2, .5, .6, .7]))
    if own: settings["kernel_function"] = _own_kernel
    host, device = GP(x, y, **settings), GP(x, y, compute_device="gpu", args=dict(ON_CPU), **settings)
    assert device.kv.mixed and (device.prior._K is None) is not own
    trial = host.hyperparameters * 1.1
    for h in (None, trial, trial):
        assert np.isclose(host.log_likelihood(h), device.log_likelihood(h), atol=1e-2)
        np.testing.assert_allclose(host.neg_log_likelihood_gradient(h), device.neg_log_likelihood_gradient(h), atol=0.02)
    for step in range(3):
        a, b = host.posterior_covariance(x_pred), device.posterior_covariance(x_pred)
        for key in ("v(x)", "S"): np.testing.assert_allclose(a[key], b[key], atol=1e-6)
        np.testing.assert_allclose(a["v(x)"], device.posterior_covariance(x_pred, variance_only=True)["v(x)"], atol=1e-6)
        np.testing.assert_allclose(host.posterior_mean(x_pred)["m(x)"], device.posterior_mean(x_pred)["m(x)"], atol=1e-7)
        np.testing.assert_allclose(host.kv.solve(np.ones(N + 4 * step)), device.kv.solve(np.ones(N + 4 * step)), rtol=1e-6)
        if step == 0: new = x_pred[:4]
        else: new = x_pred[4:8] + 0.01
        if step < 2:
            for gp in (host, device):
                gp.update_gp_data(new, np.ones((4,) + y.shape[1:]), noise_variances_new=np.full(4, 0.02), rank_n_update=True)
        assert device.kv.mixed
        device = pickle.loads(pickle.dumps(device)) if step else copy.deepcopy(device)
    np.testing.assert_allclose(host.K, device.K)
    np.testing.assert_allclose(host.kv.Chol_factor, device.kv.Chol_factor, atol=1e-10)


def test_training_reaches_the_same_optimum_and_frees_the_gpu():
    x, y, _ = _data()
    bounds = np.array([[1e-2, 1e3]] + [[1e-2, 1e2]] * 3 + [[1e-5, 1.]])
    gps = [GP(x, y), GP(x, y, compute_device="gpu", args=dict(ON_CPU))]
    for gp in gps: gp.train(hyperparameter_bounds=bounds, n_restarts=1)
    assert gps[1].kv.mixed
    assert abs(gps[0].log_likelihood() - gps[1].log_likelihood()) < 0.02
    ml = gps[1].marginal_likelihood
    with ml.keep_last_evaluation():
        assert gps[1].kv._mixed_factor is None
        L = ml.log_likelihood(gps[1].hyperparameters)
        g = ml.neg_log_likelihood_gradient(gps[1].hyperparameters)   # overwrites the factor
        assert ml.log_likelihood(gps[1].hyperparameters) == L
        assert np.array_equal(ml.neg_log_likelihood_gradient(gps[1].hyperparameters), g)
    assert gps[1].kv.mixed_factor is not None


def test_training_stops_at_the_accuracy_of_the_likelihood():
    """The objective is a parabola with rounding errors of 1e-3: below them a line search only wastes evaluations."""
    evaluations = {}
    for error in (None, lambda: 1e-3):
        rng, count = np.random.default_rng(0), [0]

        def objective(h):
            count[0] += 1
            return 100.0 + np.sum(np.log(h / 0.7) ** 2) + 1e-3 * rng.random()

        x, _ = GPtraining.local_optimize(objective, lambda h: 2.0 * np.log(h / 0.7) / h, None,
                                         np.array([[1e-3, 1e3]] * 3), np.array([5.0, 0.01, 30.0]), n_restarts=1,
                                         log_scale="auto", objective_error=error)
        evaluations[error is None] = count[0]
        np.testing.assert_allclose(x, 0.7, rtol=0.1)
    assert evaluations[False] <= evaluations[True]

    x, y, _ = _data()
    gp = GP(x, y, kernel_function="matern", compute_device="gpu", args=ON_CPU)
    ml = gp.marginal_likelihood
    assert ml.evaluation_error() == 0.0
    ml.log_likelihood(gp.hyperparameters)
    assert 0.0 < ml.evaluation_error() < 1e-2


def test_float64_takes_over_where_float32_is_not_enough(monkeypatch):
    x, y, x_pred = _data()
    settings = dict(noise_variances=np.full(N, 0.02), init_hyperparameters=np.array([1.2, .5, .6, .7]))
    host = GP(x, y, **settings)
    for own in (False, True):
        kernel = dict(kernel_function=_own_kernel) if own else {}
        device = GP(x, y, compute_device="gpu", args=dict(ON_CPU), **settings, **kernel)
        with monkeypatch.context() as patch:
            patch.setattr(gp_mixed, "MAX_ERROR", 0.0)
            patch.setattr(gp_mixed, "SMALL_ERROR", 0.0)
            assert np.isclose(host.log_likelihood(host.hyperparameters), device.log_likelihood(host.hyperparameters), rtol=1e-12)
            device.update_gp_data(x_pred, np.ones(9), noise_variances_new=np.full(9, 0.02), rank_n_update=True)
            assert not device.kv.mixed and len(device.kv.Chol_factor) == N + 9
            device.update_gp_data(x_pred + .01, np.ones(9), noise_variances_new=np.full(9, 0.02), rank_n_update=True)
            assert not device.kv.mixed and len(device.kv.Chol_factor) == N + 18
    # with a factor that is far off the refinement diverges
    factor = MixedFactor(DefaultKernelMatrix(x, host.hyperparameters, np.full(N, 0.02), "torch", ON_CPU))
    factor.logdet()
    factor.matrix.V += 1.0
    with pytest.raises(NotAccurate, match="converge"): factor.solve(np.ones((N, 1)))


def test_the_second_order_of_the_log_determinant(monkeypatch):
    x, _, _ = _data()
    hps, V = np.array([1.2, .5, .6, .7]), np.full(N, 0.02)
    monkeypatch.setattr(gp_mixed, "SMALL_ERROR", 0.0)
    factor = MixedFactor(DefaultKernelMatrix(x, hps, V, "torch", ON_CPU))
    exact = np.linalg.slogdet(kernels.matern_anisotropic_diff1(x, x, hps) + np.diag(V))[1]
    assert abs(factor.logdet() - exact) < 1e-3 and 0.0 < factor.error < 1e-3


def test_where_mixed_precision_applies():
    x, y, _ = _data()
    settings = dict(noise_variances=np.full(N, 0.02), init_hyperparameters=np.array([1.2, .5, .6, .7]), compute_device="gpu")
    assert not GP(x, y, args={**ON_CPU, "GPU_precision": "double"}, **settings).kv.mixed
    assert not GP(x[:50], y[:50], args=dict(ON_CPU), **{**settings, "noise_variances": np.full(50, 0.02)}).kv.mixed
    assert not GP(x, y, args=dict(ON_CPU), linalg_mode="CholInv", **settings).kv.mixed
    with pytest.raises(ValueError, match="GPU_precision"): GP(x, y, args={**ON_CPU, "GPU_precision": "half"}, **settings)


def test_running_out_of_memory_is_not_hidden(monkeypatch):
    x, _, _ = _data()

    def no_memory(*a): raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(gp_mixed, "_device_cholesky", no_memory)
    with pytest.raises(RuntimeError, match="out of memory"):
        gp_mixed.evaluate(DefaultKernelMatrix(x, np.array([1., .5, .5, .5]), np.full(N, .1), "torch", ON_CPU), np.ones((N, 1)))


def test_states_of_older_pickles():
    x, y, _ = _data(n=40)
    gp = GP(x, y, noise_variances=np.full(40, 0.02))
    for part, name in ((gp.prior, "K"), (gp.kv, "Chol_factor")):
        state, value = part.__getstate__(), getattr(part, name)
        state[name] = state.pop("_" + name)
        old = type(part).__new__(type(part))
        old.__setstate__(state)
        assert getattr(old, name) is value
