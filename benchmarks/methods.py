"""The models under test. Add one with a decorated function; nothing else has to change.

Regression: `f(x, y, threads)` imports what it needs, then yields. What runs after that first `yield` is timed as
training; it ends by yielding a function `predict(x_test) -> mean, variance of a new noisy observation` (variance
None if the model has none), which is timed as prediction.

Optimization and mapping: `f(x, y, seed)` is a generator that yields the next point, shape (1, D), and is sent
the measured value, shape (1,). It gets the initial points and maximizes.

`where` names the environment a method runs in: "ours" once per version of fvGP/gpCAM, "competitors" once.

`min_n` is for approximations made for many points, which would only waste time below.

Two tracks, never to be mixed in one ranking:

default    what a user gets without choosing anything (the size of an approximation included)
matched    the same model for every library: constant mean, Matern-3/2 kernel with one length scale per input,
           learned noise variance, one optimizer run from the same start, float64
"""
import numpy as np

METHODS = {}
START = {"signal": 1., "length": .3, "noise": .05}      # of the matched track
# Wide, because GPyTorch and GPBoost have no bounds: a bound that is reached would be a different model.
BOUNDS = {"signal": (1e-3, 1e5), "length": (1e-3, 1e4), "noise": (1e-6, 1.)}


class Unsupported(Exception):
    """This version or library cannot do that: recorded as such, not as a failure."""


def method(name, suite, where, track="default", dims=(1, 10 ** 6), min_n=0, note=""):
    def register(f):
        METHODS[name] = dict(name=name, suite=suite, where=where, track=track, dims=dims, min_n=min_n, note=note, run=f)
        return f
    return register


# ---- fvGP --------------------------------------------------------------------------------------------------
def _fvgp_predict(gp):
    def predict(x):
        return gp.posterior_mean(x)["m(x)"], \
            gp.posterior_covariance(x, variance_only=True, add_noise=True)["v(x)"]
    return predict


def _learned_noise(D):
    """Arguments of GP for a learned noise variance, the last hyperparameter; works with every fvGP 4.9+."""
    return dict(init_hyperparameters=np.r_[START["signal"], np.full(D, START["length"]), START["noise"]],
                noise_function=lambda x, h: np.full(len(x), h[-1]),
                noise_function_grad=lambda x, h: np.r_[np.zeros((len(h) - 1, len(x))), np.ones((1, len(x)))])


@method("fvgp", "regression", "ours", note="GP(x, y).train(), nothing chosen")
def fvgp_default(x, y, threads):
    from fvgp import GP
    yield
    gp = GP(x, y)
    gp.train()
    yield _fvgp_predict(gp)


@method("fvgp_matched", "regression", "ours", "matched", note="dense GP, one start")
def fvgp_matched(x, y, threads):
    from fvgp import GP
    D = x.shape[1]
    yield
    gp = GP(x, y, **_learned_noise(D))
    gp.train(hyperparameter_bounds=np.array([BOUNDS["signal"], *[BOUNDS["length"]] * D, BOUNDS["noise"]]),
             method="local", n_restarts=1)
    yield _fvgp_predict(gp)


@method("fvgp_choose", "regression", "ours", note="choose_gp(x, y): fvGP picks the class")
def fvgp_choose(x, y, threads):
    try: from fvgp import choose_gp
    except ImportError: raise Unsupported("no choose_gp in this version")
    yield
    gp = choose_gp(x, y)
    gp.train()
    yield _fvgp_predict(gp)


@method("fvgp_tabular", "regression", "ours", note="kernel_function='tabular': values and ranks, smooth and rough")
def fvgp_tabular(x, y, threads):
    from fvgp import GP
    yield
    try: gp = GP(x, y, kernel_function="tabular")
    except AssertionError: raise Unsupported("no tabular kernel in this version")
    gp.train()
    yield _fvgp_predict(gp)


@method("fvgp_sle", "regression", "ours", min_n=2000, note="sparse + low rank kernel")
def fvgp_sle(x, y, threads):
    try: from fvgp.sle import SLEKernel  # noqa: F401
    except ImportError: raise Unsupported("no SLE kernel in this version")
    from fvgp import GP
    yield
    gp = GP(x, y, kernel_function="sle")
    gp.train(n_restarts=1)
    yield _fvgp_predict(gp)


@method("fvgp_grid", "regression", "ours", dims=(2, 2), min_n=2000, note="GridGP, Matern-1 on a grid")
def fvgp_grid(x, y, threads):
    try: from fvgp.grid_gp import GridGP
    except ImportError: raise Unsupported("no GridGP in this version")
    yield
    gp = GridGP(x, y)
    gp.train()
    yield _fvgp_predict(gp)


@method("fvgp_vecchia", "regression", "ours", note="VecchiaGP, nearest neighbors")
def fvgp_vecchia(x, y, threads):
    try: from fvgp import VecchiaGP
    except ImportError: raise Unsupported("no VecchiaGP in this version")
    yield
    gp = VecchiaGP(x, y)
    gp.train()
    yield _fvgp_predict(gp)


@method("fvgp_additive", "regression", "ours", note="dense GP, Matern 5/2 plus a Gaussian kernel per input")
def fvgp_additive(x, y, threads):
    try: import fvgp.smooth_kernels  # noqa: F401
    except ImportError: raise Unsupported("no additive kernel in this version")
    from fvgp import GP
    yield
    gp = GP(x, y, kernel_function="additive")
    gp.train()
    yield _fvgp_predict(gp)


@method("fvgp_inducing", "regression", "ours", note="InducingGP, smooth functions")
def fvgp_inducing(x, y, threads):
    try: from fvgp import InducingGP
    except ImportError: raise Unsupported("no InducingGP in this version")
    yield
    gp = InducingGP(x, y)
    gp.train()
    yield _fvgp_predict(gp)


# ---- Competitors, regression -------------------------------------------------------------------------------
@method("sklearn", "regression", "competitors", "matched", note="scikit-learn, dense GP")
def sklearn_gp(x, y, threads):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    yield
    kernel = ConstantKernel(START["signal"], BOUNDS["signal"]) * \
        Matern([START["length"]] * x.shape[1], BOUNDS["length"], nu=1.5) + WhiteKernel(START["noise"], BOUNDS["noise"])
    gp = GaussianProcessRegressor(kernel).fit(x, y)

    def predict(xt):
        mean, sd = gp.predict(xt, return_std=True)
        return mean, sd ** 2
    yield predict


@method("gpytorch", "regression", "competitors", "matched", note="GPyTorch, dense GP, Cholesky")
def gpytorch_exact(x, y, threads):
    import gpytorch as G
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models.gpytorch import GPyTorchModel
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float64)

    class Model(G.models.ExactGP, GPyTorchModel):
        _num_outputs = 1

        def __init__(self, x, y, likelihood):
            super().__init__(x, y, likelihood)
            self.mean_module = G.means.ConstantMean()
            self.covar_module = G.kernels.ScaleKernel(G.kernels.MaternKernel(1.5, ard_num_dims=x.shape[1]))

        def forward(self, x):
            return G.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

    def exact():    # fresh objects each time: these context managers cannot be entered twice
        return G.settings.max_cholesky_size(10 ** 9), G.settings.fast_computations(False, False, False)
    yield
    likelihood = G.likelihoods.GaussianLikelihood()
    model = Model(torch.tensor(x), torch.tensor(y), likelihood)
    likelihood.noise = START["noise"]
    model.covar_module.outputscale = START["signal"]
    model.covar_module.base_kernel.lengthscale = START["length"]
    a, b = exact()
    with a, b: fit_gpytorch_mll(G.mlls.ExactMarginalLogLikelihood(likelihood, model))
    model.eval(), likelihood.eval()

    def predict(xt):
        a, b = exact()
        with torch.no_grad(), a, b:
            p = likelihood(model(torch.tensor(xt)))
            return p.mean.numpy(), p.variance.numpy()
    yield predict


@method("botorch", "regression", "competitors", note="BoTorch SingleTaskGP, its own priors")
def botorch_default(x, y, threads):
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from gpytorch.mlls import ExactMarginalLogLikelihood
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float64)
    yield
    model = SingleTaskGP(torch.tensor(x), torch.tensor(y[:, None]))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))

    def predict(xt):
        with torch.no_grad():
            p = model.posterior(torch.tensor(xt), observation_noise=True)
            return p.mean.numpy(), p.variance.numpy()
    yield predict


@method("svgp", "regression", "competitors", min_n=2000, note="GPyTorch, 512 inducing points, 1500 steps of Adam, float32")
def svgp(x, y, threads):
    import gpytorch as G
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    n = len(x)

    class Model(G.models.ApproximateGP):
        def __init__(self, z):
            q = G.variational.CholeskyVariationalDistribution(len(z))
            super().__init__(G.variational.VariationalStrategy(self, z, q, learn_inducing_locations=True))
            self.mean_module = G.means.ConstantMean()
            self.covar_module = G.kernels.ScaleKernel(G.kernels.MaternKernel(1.5, ard_num_dims=z.shape[1]))

        def forward(self, x):
            return G.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))
    yield
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    model, likelihood = Model(X[:512].clone()), G.likelihoods.GaussianLikelihood()
    elbo, steps = G.mlls.VariationalELBO(likelihood, model, n), 1500
    optimizer = torch.optim.Adam([*model.parameters(), *likelihood.parameters()], .01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        batch = torch.randint(n, (min(n, 1024),))
        optimizer.zero_grad()
        (-elbo(model(X[batch]), Y[batch])).backward()
        optimizer.step(), schedule.step()
    model.eval(), likelihood.eval()

    def predict(xt):
        with torch.no_grad(): p = likelihood(model(torch.tensor(xt, dtype=torch.float32)))
        return p.mean.numpy(), p.variance.numpy()
    yield predict


def _gpboost(approximation):
    def run(x, y, threads):
        import gpboost
        yield
        inducing = {"num_ind_points": min(200, len(x) // 2)} if approximation == "full_scale_vecchia" else {}
        gp = gpboost.GPModel(gp_coords=x, cov_function="matern_ard", cov_fct_shape=1.5, gp_approx=approximation,
                             likelihood="gaussian", num_parallel_threads=threads, **inducing)
        gp.fit(y=y, X=np.ones((len(x), 1)))     # X: the constant mean

        def predict(xt):
            p = gp.predict(gp_coords_pred=xt, X_pred=np.ones((len(xt), 1)), predict_var=True, predict_response=True)
            return p["mu"], p["var"]
        yield predict
    return run


method("gpboost", "regression", "competitors", "matched", note="GPBoost, dense GP, its own start")(_gpboost("none"))
method("gpboost_vecchia", "regression", "competitors", note="GPBoost, nearest neighbors")(_gpboost("vecchia"))
method("gpboost_vif", "regression", "competitors", note="GPBoost, inducing points + neighbors")(
    _gpboost("full_scale_vecchia"))


@method("trees", "regression", "competitors", note="not a GP: scikit-learn gradient boosting, no error bars")
def trees(x, y, threads):
    from sklearn.ensemble import HistGradientBoostingRegressor
    yield
    model = HistGradientBoostingRegressor(random_state=0).fit(x, y)
    yield lambda xt: (model.predict(xt), None)


@method("catboost", "regression", "competitors", note="not a GP: CatBoost, one variance from held-out errors")
def catboost(x, y, threads):
    from catboost import CatBoostRegressor

    def fit(x, y):
        return CatBoostRegressor(verbose=0, thread_count=threads, random_seed=0, allow_writing_files=False).fit(x, y)
    yield
    part = np.random.default_rng(0).permutation(len(y)) % 5
    variance = np.mean(np.concatenate([fit(x[part != i], y[part != i]).predict(x[part == i]) - y[part == i]
                                       for i in range(5)]) ** 2)
    model = fit(x, y)
    yield lambda xt: (model.predict(xt), np.full(len(xt), variance))


@method("mean", "regression", "competitors", note="floor: the average and the variance of the data")
def mean(x, y, threads):
    yield
    m, v = y.mean(), y.var()
    yield lambda xt: (np.full(len(xt), m), np.full(len(xt), v))


# ---- gpCAM: optimization and mapping -----------------------------------------------------------------------
def _gpcam(acquisition, make="GPOptimizer"):
    def run(x, y, seed):
        import gpcam
        if not hasattr(gpcam, make): raise Unsupported(f"no {make} in this version")
        np.random.seed(seed)
        gp, box = getattr(gpcam, make)(x, y), np.array([[0., 1.]] * x.shape[1])
        while True:
            gp.train()
            new = np.clip(np.asarray(gp.ask(box, acquisition_function=acquisition)["x"], float), 0, 1)
            value = yield new
            gp.tell(new, value, append=True)
    return run


method("gpcam_ei", "optimization", "ours", note="expected improvement")(_gpcam("expected improvement"))
method("gpcam_nei", "optimization", "ours", note="noisy expected improvement")(_gpcam("noisy expected improvement"))
method("gpcam_ucb", "optimization", "ours", note="upper confidence bound")(_gpcam("ucb"))
method("gpcam_vecchia_ei", "optimization", "ours", note="VecchiaGPOptimizer, expected improvement")(
    _gpcam("expected improvement", "VecchiaGPOptimizer"))
method("gpcam_auto", "optimization", "ours", note="AutoOptimizer picks the model, expected improvement")(
    _gpcam("expected improvement", "AutoOptimizer"))
method("gpcam_variance", "mapping", "ours", note="where the posterior variance is largest")(_gpcam("variance"))
method("gpcam_auto_map", "mapping", "ours", note="AutoOptimizer picks the model, largest posterior variance")(
    _gpcam("variance", "AutoOptimizer"))


def _botorch(acquisition):
    def run(x, y, seed):
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.optim import optimize_acqf
        from gpytorch.mlls import ExactMarginalLogLikelihood
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(seed)
        D = x.shape[1]
        box = torch.tensor([[0.] * D, [1.] * D])
        while True:
            model = SingleTaskGP(torch.tensor(x), torch.tensor(y[:, None]))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            if acquisition == "nei":
                from botorch.acquisition.logei import qLogNoisyExpectedImprovement
                f = qLogNoisyExpectedImprovement(model, torch.tensor(x))
            else:
                from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
                f = qNegIntegratedPosteriorVariance(model, torch.rand(256, D))
            new = optimize_acqf(f, box, q=1, num_restarts=10, raw_samples=512)[0].detach().numpy()
            value = yield new
            x, y = np.r_[x, new], np.r_[y, value]
    return run


method("botorch_nei", "optimization", "competitors", note="BoTorch, log noisy expected improvement")(_botorch("nei"))
method("botorch_nipv", "mapping", "competitors", note="BoTorch, integrated posterior variance")(_botorch("nipv"))


def _optuna(sampler, **settings):
    def run(x, y, seed):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        names = [f"x{j}" for j in range(x.shape[1])]
        space = {name: optuna.distributions.FloatDistribution(0, 1) for name in names}
        study = optuna.create_study(direction="maximize",
                                    sampler=getattr(optuna.samplers, sampler)(seed=seed, n_startup_trials=0, **settings))
        for point, value in zip(x, y):
            study.add_trial(optuna.trial.create_trial(params=dict(zip(names, map(float, point))), distributions=space,
                                                      value=float(value)))
        while True:
            trial = study.ask(space)
            value = yield np.array([[trial.params[name] for name in names]])
            study.tell(trial, float(value[0]))
    return run


method("optuna_gp", "optimization", "competitors", note="Optuna, GP sampler")(
    _optuna("GPSampler", deterministic_objective=False))
method("optuna_tpe", "optimization", "competitors", note="not a GP: Optuna's default, density estimates")(
    _optuna("TPESampler"))


def _random(x, y, seed):
    rng = np.random.default_rng([seed, 29])
    while True: yield rng.random((1, x.shape[1]))


def _sobol(x, y, seed):
    from scipy.stats import qmc
    points = qmc.Sobol(x.shape[1], seed=seed).random(1024)
    for point in points: yield point[None]


method("random", "optimization", "competitors", note="floor: random points")(_random)
method("sobol", "optimization", "competitors", note="floor: evenly spread points")(_sobol)
method("random_map", "mapping", "competitors", note="floor: random points")(_random)
method("sobol_map", "mapping", "competitors", note="evenly spread points, decided in advance")(_sobol)
