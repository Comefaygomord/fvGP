"""fvgp.model_choice: the rules, the comparison, and choosing by hand."""
import numpy as np
import pytest

from fvgp import GP, GridGP, InducingGP, Model, VecchiaGP, choose_gp, choose_model, model_choice, register_model
from fvgp.model_choice import MODELS, Problem, candidates
from fvgp.sle import SLEKernel

pytestmark = pytest.mark.filterwarnings("ignore:Hyperparameters")


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    """The same choices on a computer with a GPU."""
    monkeypatch.setattr(model_choice, "_free_gpu_memory", lambda: 0)


def _data(n=120, D=2, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, D))
    return x, np.sin(6 * x[:, 0]) + noise * rng.standard_normal(n)


class Constant:
    """A model that predicts ``mean`` with the variance ``v``, whatever the data."""
    built = []

    def __init__(self, x, y, noise_variances=None, mean=0.0, v=1.0):
        self.mean, self.v, self.known = mean, v, noise_variances is not None
        Constant.built.append(len(x))

    def train(self): pass

    def posterior_mean(self, x): return {"m(x)": np.full(len(x), self.mean)}

    def posterior_covariance(self, x, variance_only, add_noise):
        assert add_noise != self.known                      # known noise belongs to the points, and is added to them
        return {"v(x)": np.full(len(x), self.v)}


@pytest.fixture
def models(monkeypatch):
    """An empty list of models; what is registered disappears after the test."""
    monkeypatch.setattr(model_choice, "MODELS", {"gp": MODELS["gp"]})
    monkeypatch.setitem(model_choice.MODELS, "gp", Model("gp", GP, lambda p: False))
    Constant.built.clear()
    return lambda name, **kwargs: register_model(Model(name, Constant, lambda p: True, kwargs))


def test_rules():
    big = 1e15
    def names(n, D, outputs=1, memory=big):
        return [m.name for m in MODELS.values() if m.suits(Problem(n, D, outputs, memory))]
    assert names(100, 3) == names(2500, 3) == ["additive", "gp", "tabular"] and names(29, 3) == ["gp", "tabular"]
    assert names(2501, 3) == names(5000, 3) == ["gp", "tabular", "inducing"]
    assert names(5001, 3) == names(10 ** 7, 1) == ["vecchia52", "vecchia", "inducing"]
    assert names(4000, 3, memory=1e8) == ["vecchia52", "vecchia", "inducing"]     # no room for the matrix
    assert names(10 ** 6, 3, outputs=2) == names(10 ** 6, 0) == ["gp"]            # several outputs, or not vectors
    assert "grid" in names(10 ** 6, 2) and "grid" not in names(10 ** 6, 3)


def test_rules_with_a_gpu(monkeypatch):
    monkeypatch.setattr(model_choice, "_free_gpu_memory", lambda: 15e9)
    def names(n, D=3, outputs=1, memory=1e15):
        return [m.name for m in MODELS.values() if m.suits(Problem(n, D, outputs, memory))]
    assert names(1000) == ["additive", "gp", "tabular"]
    assert names(3000) == ["gp_gpu", "tabular", "inducing"] and names(20000) == ["gp_gpu", "inducing"]
    assert names(20001) == names(20000, memory=1e9) == ["vecchia52", "vecchia", "inducing"]
    assert names(3000, outputs=2) == names(3000, D=0) == ["gp"]
    monkeypatch.setattr(model_choice, "_free_gpu_memory", lambda: 1e9)
    assert names(3000) == ["gp_gpu", "tabular", "inducing"] and names(20000) == ["vecchia52", "vecchia", "inducing"]


def test_looking_for_a_gpu(monkeypatch):
    monkeypatch.undo()                                                             # the real functions
    def load(name): raise OSError(name)
    monkeypatch.setattr(model_choice.ctypes, "CDLL", load)
    monkeypatch.setattr(model_choice, "_free_memory_of_engine", lambda: 7)
    assert model_choice._free_gpu_memory() == 0
    monkeypatch.setattr(model_choice.ctypes, "CDLL", lambda name: None)            # a driver: now ask the engine
    assert model_choice._free_gpu_memory() == 7
    monkeypatch.undo()
    monkeypatch.setattr(model_choice.gp_lin_alg, "get_gpu_engine", lambda args: None)
    assert model_choice._free_memory_of_engine() == 0


def test_candidates(monkeypatch):
    x, y = _data()
    assert Problem.of(x, y[:, None]).simple and not Problem.of(x, np.stack([y, y], 1)).simple
    assert not Problem.of([tuple(p) for p in x], y).simple
    monkeypatch.setattr(model_choice, "GRID_MIN_POINTS", 100)
    monkeypatch.setattr(model_choice, "DENSE_MAX_POINTS", 50)
    assert [m.name for m in candidates(x, y)] == ["grid"]                          # alone: nothing is compared with it
    assert [m.name for m in candidates(x, y, {GP, VecchiaGP})] == ["vecchia52", "vecchia"]
    assert [m.name for m in candidates(x, y, {GP})] == ["gp"]                      # what is left when nothing fits
    assert isinstance(choose_gp(x, y), GridGP)


@pytest.mark.parametrize("known", [False, True])
def test_the_better_prediction_wins(models, known):
    x, y = _data()
    v = np.full(len(x), 0.01) if known else None
    for name, mean in (("off", 3.0), ("close", 0.4), ("far", 9.0)): models(name, mean=mean)
    choice = choose_model(x, y, v)
    assert choice.model.name == "close" and "best" in choice.reason
    test = np.concatenate([test for _, test in model_choice._splits(np.arange(len(x)))])
    assert sorted(test) == list(range(len(x)))                                     # every point is predicted once
    variance = 1.0 + (0.01 if known else 0.0)
    assert np.isclose(choice.scores["close"],
                      np.mean(-0.5 * (np.log(2 * np.pi * variance) + (y - 0.4) ** 2 / variance)))


def test_honest_variances_count(models):
    x, y = _data()
    models("too sure", mean=0.4, v=1e-3)
    models("honest", mean=0.4, v=0.6)
    assert choose_model(x, y).model.name == "honest"


def test_ties_go_to_the_first(models):
    x, y = _data()
    models("first", mean=y.mean() + 0.01)
    models("second", mean=y.mean())
    choice = choose_model(x, y)
    assert choice.scores["second"] > choice.scores["first"]
    assert choice.model.name == "first" and "statistical error" in choice.reason


def test_few_and_many_points(models):
    models("a")
    x, y = _data(29)
    assert choose_model(x, y).model.name == "a" and not Constant.built             # one candidate
    models("b", mean=0.4)
    choice = choose_model(x, y)
    assert choice.model.name == "a" and "too few" in choice.reason and not Constant.built
    x, y = _data(3000)
    choose_model(x, y)
    # five parts of 300 points, and then of 1250, for both
    assert Constant.built == 10 * [240] + 10 * [1000]
    Constant.built.clear()
    x, y = _data(700)                                                              # 350 points would say little more
    choose_model(x, y)
    assert Constant.built == 10 * [240]


def test_only_what_can_still_win_gets_more_points(models):
    x, y = _data(3000)
    models("far", mean=9.0)
    models("close", mean=0.4)
    assert choose_model(x, y).model.name == "close" and Constant.built == 10 * [240]
    models("as close", mean=0.41)
    Constant.built.clear()
    choice = choose_model(x, y)
    assert Constant.built == 15 * [240] + 10 * [1000] and set(choice.scores) == {"far", "close", "as close"}


def test_a_failing_model_does_not_win(models):
    x, y = _data()
    models("nan", mean=np.nan)
    models("error", unknown=1)
    choice = choose_model(x, y)
    assert choice.model.name == "nan" and choice.scores == {"nan": -np.inf, "error": -np.inf}
    models("works")
    assert choose_model(x, y).model.name == "works"


def test_smooth_and_rough_functions(monkeypatch):
    monkeypatch.setattr(model_choice, "DENSE_MAX_POINTS", 50)
    rng = np.random.default_rng(0)
    x = rng.random((1000, 2))
    smooth = np.sin(5 * x[:, 0]) * np.cos(4 * x[:, 1]) + 1e-3 * rng.standard_normal(1000)
    assert choose_model(x, smooth, classes={VecchiaGP}).model.name == "vecchia52"
    gp = choose_gp(x, smooth)
    assert isinstance(gp, InducingGP) and len(gp.y_data) == 1000
    rough = np.abs(np.sin(9 * x[:, 0])) + np.sign(x[:, 1] - 0.5) + 1e-3 * rng.standard_normal(1000)
    assert choose_model(x, rough, classes={VecchiaGP}).model.name == "vecchia"
    monkeypatch.setattr(model_choice, "DENSE_MAX_POINTS", 5000)
    choice = choose_model(x, smooth)
    assert set(choice.scores) == {"additive", "gp", "tabular"} and choice.model.name == "additive"


def test_by_hand():
    x, y = _data()
    v = np.full(len(x), 0.01)
    assert type(choose_gp(x, y)) is type(choose_gp(x, y, model="gp")) is GP
    assert choose_gp(x, y, model="vecchia").nu == 1.5
    gp = choose_gp(x, y, v, model="vecchia52", neighbors=7)
    assert gp.nu == 2.5 and gp.neighbors == 7 and gp.noise_known
    assert isinstance(choose_gp(x, y, model="grid", nodes=30), GridGP)
    pytest.importorskip("torch")
    gp = choose_gp(x, y, model="gp_gpu", args={"GPU_engine": "torch", "GPU_device": "cpu"})
    assert type(gp) is GP and gp.data.compute_device == "gpu"
    assert isinstance(choose_gp(x, y, model="sle").prior.kernel, SLEKernel)
    with pytest.raises(ValueError, match="'auto', 'additive', 'gp'"): choose_gp(x, y, model="forest")
    with pytest.raises(ValueError, match="name of the choice"): register_model(Model("auto", GP, lambda p: True))


def test_arguments_of_gp_mean_gp(monkeypatch):
    monkeypatch.setattr(model_choice, "DENSE_MAX_POINTS", 50)
    x, y = _data()
    assert isinstance(choose_gp(x, y, kernel_function="matern"), GP)
    points = [tuple(p) for p in x]
    assert isinstance(choose_gp(points, y, init_hyperparameters=np.ones(1),
                                kernel_function=lambda a, b, h: h[0] * np.eye(len(a), len(b))), GP)
    assert isinstance(choose_gp(x, np.stack([y, y], axis=1)), GP)
