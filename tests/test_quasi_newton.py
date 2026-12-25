"""fvgp.quasi_newton, and what is built on it: the last steps of training, and training that goes on from another one."""
import pickle
import warnings

import numpy as np
import pytest

from fvgp import GP, InducingGP, VecchiaGP, choose_gp, choose_model, quasi_newton
from fvgp.gp_training import GPtraining

rng = np.random.default_rng(0)
A = rng.standard_normal((4, 4))
HESSIAN = A @ A.T + np.eye(4)
TOP = np.array([.5, -1., 2., 0.])
BOUNDS = np.array([[-5., 5.]] * 4)


def _quadratic(t):
    d = t - TOP
    return -.5 * d @ HESSIAN @ d, -HESSIAN @ d


def _data(n, D=2, seed=0):
    r = np.random.default_rng(seed)
    x = r.random((n, D))
    return x, np.sin(6. * x[:, 0]) + x[:, 1] ** 2 + .1 * r.standard_normal(n)


def _count(monkeypatch, cls=GP):
    """The sizes of the data at every likelihood that is evaluated."""
    from fvgp.gp_marginal_likelihood import GPMarginalLikelihood
    calls, original = [], GPMarginalLikelihood.neg_log_likelihood
    monkeypatch.setattr(GPMarginalLikelihood, "neg_log_likelihood",
                        lambda self, *a, **k: calls.append(len(self.x_data)) or original(self, *a, **k))
    return calls


def test_curvature():
    found = quasi_newton.curvature(lambda t: _quadratic(t)[1], np.array([1., 1., 1., 5.]), BOUNDS)
    assert np.allclose(found, HESSIAN)
    # a direction that curves the wrong way counts by its size
    assert np.allclose(quasi_newton.curvature(lambda t: np.array([1., -2.]) * t, np.ones(2), BOUNDS[:2]), np.diag([1., 2.]))


@pytest.mark.parametrize("later", [False, True])
def test_climb_needs_few_evaluations(later):
    calls, reports = [], []

    def evaluate(t):
        calls.append(t)
        value, slope = _quadratic(t)
        return value, (lambda: slope) if later else slope
    t, value, H = quasi_newton.climb(evaluate, np.zeros(4), HESSIAN, BOUNDS, 50, gain=1e-8,
                                     report=lambda t, value, iteration: reports.append(iteration))
    assert np.allclose(t, TOP, atol=1e-3) and value > -1e-6 and len(calls) < 12
    assert np.allclose(H, HESSIAN)
    assert reports == list(range(1, len(reports) + 1))
    first, *_ = quasi_newton.climb(evaluate, np.zeros(4), HESSIAN, BOUNDS, 50, report=lambda *a: True)
    assert np.allclose(first, calls[-1])


def test_climb_respects_the_bounds():
    bounds = BOUNDS.copy()
    bounds[2, 1] = 1.
    t, *_ = quasi_newton.climb(_quadratic, np.zeros(4), HESSIAN, bounds, 50, gain=1e-8)
    free = [0, 1, 3]
    assert t[2] == 1. and np.allclose(_quadratic(t)[1][free], 0., atol=1e-3)


def test_a_flat_direction_does_not_stop_the_others():
    H = np.diag([1e4, 1e-6])
    step = quasi_newton._step(H, np.array([1e3, 1e-2]))
    assert .08 < step[0] <= .1 and .3 < step[1] <= 1.


@pytest.mark.parametrize("kernel", ["matern", "additive"])
def test_training_ends_at_the_optimum(kernel):
    x, y = _data(120)
    gp = GP(x, y, kernel_function=kernel)
    np.random.seed(0)
    gp.train()
    reached = gp.log_likelihood()
    gp.train(tolerance=1e-7, n_restarts=1)
    assert gp.log_likelihood() < reached + .1


def test_climb_stops_at_the_error_of_the_objective(capsys):
    def f(h): return -_quadratic(np.log(h))[0]
    def g(h): return -_quadratic(np.log(h))[1] / h
    bounds = np.exp(BOUNDS)
    x, value, _ = GPtraining.climb(f, g, bounds, np.ones(4), tolerance=1e-8, info=True)
    assert np.allclose(np.log(x), TOP, atol=1e-2) and value < 1e-3
    precise = capsys.readouterr().out.count("iteration")
    GPtraining.climb(f, g, bounds, np.ones(4), tolerance=1e-8, info=True, objective_error=lambda: 10.)
    assert capsys.readouterr().out.count("iteration") == 2 < precise


def test_training_in_a_loop_goes_on_from_the_last_optimum(monkeypatch):
    x, y = _data(140)
    gp = GP(x[:100], y[:100])
    calls = _count(monkeypatch)
    gp.train()
    search = len(calls)

    def train_with(m):
        n = len(gp.x_data)
        gp.update_gp_data(x[n:m], y[n:m])
        calls.clear()
        gp.train()
        return len(calls)
    gp = pickle.loads(pickle.dumps(gp))
    assert train_with(105) < search / 3
    other = GP(x[:105], y[:105])
    other.train(n_restarts=8)
    assert gp.log_likelihood() > other.log_likelihood() - .1
    calls.clear(), gp.train()
    assert len(calls) > search / 3                      # no new data: a search was wanted
    assert train_with(110) < search / 3
    assert train_with(140) > search / 3                 # many new data
    gp.update_gp_data(x[:30], y[:30], append=False)
    assert gp._trained is None


def test_many_points_are_reached_in_steps(monkeypatch):
    monkeypatch.setattr("fvgp.gp._SUBSET_MIN_POINTS", 60)
    monkeypatch.setattr("fvgp.gp._SUBSET_POINTS", 50)
    x, y = _data(400)
    gp, calls = GP(x, y), _count(monkeypatch)
    np.random.seed(0)
    gp.train()
    assert set(calls) == {50, 100, 200, 400} and calls.count(400) < 10
    reached = gp.log_likelihood()
    gp.train(tolerance=1e-7, restart_on_subset=False)
    assert gp.log_likelihood() < reached + .1

    # a GP that went on from few points, and one that cannot be built on a part of the data
    first = GP(x[:60], y[:60])
    first.train()
    calls.clear()
    gp = GP(x, y, first.hyperparameters)
    gp._resume(first._trained)
    gp.train()
    assert set(calls) == {100, 200, 400}
    monkeypatch.setattr(GP, "_on_part", lambda *a: 1 / 0)
    H = np.eye(4)
    hps, found = gp._climb_on_parts(None, gp.hyperparameters, H, 60, 1e-4, 10)
    assert found is H and hps is gp.hyperparameters


@pytest.mark.parametrize("cls", [VecchiaGP, InducingGP])
def test_many_point_models_go_on_as_well(cls, monkeypatch):
    x, y = _data(700)
    gp = cls(x[:600], y[:600])
    evaluate, calls = cls._evaluate, []
    monkeypatch.setattr(cls, "_evaluate", lambda self, *a, **k: calls.append(1) or evaluate(self, *a, **k))
    gp.train()
    search = len(calls)
    gp.update_gp_data(x[600:], y[600:])
    calls.clear(), gp.train()
    assert len(calls) < search / 3
    fresh = cls(x, y)
    fresh.train(coarse_points=400)
    assert gp.log_likelihood() > fresh.log_likelihood() - 1.
    gp.update_gp_data(x[:50], y[:50], append=False)
    assert gp._trained is None


@pytest.mark.parametrize("n", [60, 520])
def test_the_chosen_model_goes_on_from_the_comparison(n, monkeypatch):
    x, y = _data(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.random.seed(0)
        choice = choose_model(x, y)
        assert choice.trained is not None
        np.random.seed(0)                               # for the starts of the comparison
        gp = choose_gp(x, y)
        assert np.array_equal(gp.hyperparameters, choice.trained.hyperparameters)
        calls = _count(monkeypatch)
        gp.train()
        assert n < 500 or len(calls) < 40
        fresh = choice.model.build(x, y)
        fresh.train()
        assert gp.log_likelihood() > fresh.log_likelihood() - 1.
        # a start of one's own is not overwritten
        own = choice.model.build(x, y, trained=choice.trained, init_hyperparameters=1.1 * choice.trained.hyperparameters)
        assert own._start is None


def test_tabular_goes_on(monkeypatch):
    x, y = _data(60)
    first = GP(x[:50], y[:50], kernel_function="tabular")
    first.train()
    second = GP(x, y, kernel_function="tabular", init_hyperparameters=first._trained.hyperparameters)
    second._resume(first._trained)
    second.train()
    assert np.array_equal(second._trained.start, first._trained.start)      # few points: from the beginning
