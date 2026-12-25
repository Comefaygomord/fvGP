"""Which model suits the data? The list of models, and the comparison that picks one.

No model wins everywhere, so there are several, and :py:func:`choose_model` picks in two steps.

1. **Rules.** Every :py:class:`Model` in the list says whether it is a candidate for a :py:class:`Problem`: the number
   of points, dimensions and outputs, the memory of the computer and of its GPU. These limits are about time and
   memory, which are known in advance (docs/source/api/choosing.md).
2. **A comparison on the data**, if several candidates are left. How smooth a function is cannot be read off n and D.
   Every candidate is trained on a part of the data and predicts the rest. Its score is the mean log predictive density

       mean_i log N(y_i; m(x_i), v(x_i)),

   which rewards small errors and honest variances alike (Gneiting and Raftery 2007, "Strictly proper scoring rules,
   prediction, and estimation"), and compares models with different kernels, where the marginal likelihood of
   approximations would not. All candidates predict the same points, so the difference of two models has the standard
   error std_i(difference_i) / sqrt(number of points): it is ignored unless it is larger. In a tie the model that
   comes first in the list wins.

``register_model`` adds a model to the list; nothing else has to change, in gpCAM neither if the class is known there.
dev/model_choice.md has the measurements.
"""
import ctypes
import sys
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

import numpy as np
import psutil
from loguru import logger

from . import gp_lin_alg
from .gp import GP
from .grid_gp import GridGP
from .inducing_gp import InducingGP
from .vecchia_gp import VecchiaGP

DENSE_MAX_POINTS = 5000         # up to this many points the dense GP is trained in half a minute or less
DENSE_MEMORY = 6 * 8            # bytes per entry of K that training the dense GP takes at its peak
GPU_MIN_POINTS = 2000           # from here on the dense GP goes to a CUDA GPU, if there is one: several times faster,
GPU_MAX_POINTS = 20000          # and up to here it takes about a minute there (dev/gpu_mixed_precision.md)
GPU_MEMORY = 14                 # bytes per entry of K that this takes on the card, with what torch keeps reserved
HOST_MEMORY = 3 * 8             # and on the computer, if K is asked for or the accuracy needs float64
ADDITIVE_MAX_POINTS = 2500      # beyond, the additive kernel can take minutes to train: InducingGP takes over
GRID_MIN_POINTS = 300000        # in 2-D, from here on GridGP trains faster than VecchiaGP, with equal errors
COMPARE_MIN_POINTS = 30         # with fewer points a comparison says little: the first candidate is taken
COMPARE_POINTS = 1250           # the comparison uses at most this many points
FOLDS = 5                       # each fifth is predicted from the others, up to FOLDS_MAX_POINTS points
FOLDS_MAX_POINTS = 300          # above, one fifth is enough


def _free_gpu_memory():
    """Free bytes on the CUDA GPU that fvGP would use, 0 without one."""
    try: ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError: return 0                            # no driver: spares the seconds that importing torch takes
    return _free_memory_of_engine()


def _free_memory_of_engine():
    with warnings.catch_warnings():                     # that there is no GPU is no news here
        warnings.simplefilter("ignore")
        engine = gp_lin_alg.get_gpu_engine({})
    if engine == "torch":  # pragma: no cover - needs a GPU
        import torch
        return torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    if engine == "cupy":  # pragma: no cover - needs a GPU
        import cupy
        return cupy.cuda.runtime.memGetInfo()[0]
    return 0


@dataclass(frozen=True)
class Problem:
    """What the rules can see. ``memory``: free memory in bytes; ``gpu_memory``: that of a CUDA GPU, or 0."""
    n: int
    D: int                      # 0 if the inputs are not an array of vectors
    outputs: int
    memory: float

    @classmethod
    def of(cls, x_data, y_data):
        vectors = isinstance(x_data, np.ndarray) and x_data.ndim == 2
        return cls(n=len(x_data), D=x_data.shape[1] if vectors else 0,
                   outputs=1 if np.ndim(y_data) == 1 else np.shape(y_data)[1],
                   memory=psutil.virtual_memory().available)

    @cached_property
    def gpu_memory(self): return _free_gpu_memory()

    @property
    def simple(self):
        """Vectors as inputs and one output: what the special models ask for."""
        return self.D > 0 and self.outputs == 1

    @property
    def dense(self):
        """Few enough points for a full covariance matrix on the CPU, in time and in memory."""
        return self.n <= DENSE_MAX_POINTS and DENSE_MEMORY * self.n ** 2 <= self.memory

    @property
    def dense_on_gpu(self):
        """The dense GP is better trained on the GPU: there is one, and enough and not too many points."""
        return self.simple and GPU_MIN_POINTS <= self.n <= GPU_MAX_POINTS and \
            HOST_MEMORY * self.n ** 2 <= self.memory and GPU_MEMORY * self.n ** 2 <= self.gpu_memory


@dataclass(frozen=True)
class Model:
    """
    One entry of the list of models.

    Parameters
    ----------
    name : str
        How the user asks for it: ``choose_gp(x, y, model=name)``.
    cls : type
        ``cls(x_data, y_data, noise_variances=None, **kwargs)`` builds it. Without ``noise_variances`` it has to learn
        the noise. It has the methods ``train()``, ``posterior_mean(x)`` and
        ``posterior_covariance(x, variance_only=True, add_noise=True)`` with the results of :py:class:`fvgp.GP`.
    suits : Callable
        ``suits(problem)`` is True if the model is a candidate for this :py:class:`Problem`; with
        ``lambda problem: False`` it is only used by name.
    kwargs : dict, optional
        Further arguments of ``cls``.
    alone : bool, optional
        If True, no other model is a candidate where this one is: for a model that is known to be the best choice
        there, or too slow to be tried on a part of the data.
    """
    name: str
    cls: type
    suits: Callable
    kwargs: dict = field(default_factory=dict)
    alone: bool = False

    def build(self, x_data, y_data, noise_variances=None, trained=None, **kwargs):
        """The GP. ``trained``, from a :py:class:`Choice`, lets its first ``train()`` go on from where the comparison
        ended, which takes a few steps instead of a new search."""
        kwargs = {**self.kwargs, **kwargs}
        if trained is None or not hasattr(self.cls, "_resume") or "init_hyperparameters" in kwargs:
            return self.cls(x_data, y_data, noise_variances=noise_variances, **kwargs)
        gp = self.cls(x_data, y_data, noise_variances=noise_variances, init_hyperparameters=trained.hyperparameters,
                      **kwargs)
        gp._resume(trained)
        return gp


@dataclass(frozen=True)
class Choice:
    """
    The result of :py:func:`choose_model`.

    Attributes
    ----------
    model : Model
    reason : str
        Why, in one sentence.
    scores : dict
        Mean log predictive density of every candidate that was compared, higher is better; -inf for one that failed.
        Empty if nothing had to be compared.
    trained : object
        Where the training of the model ended in the comparison, for ``model.build(..., trained=choice.trained)``. None if
        there was none.
    """
    model: Model
    reason: str
    scores: dict = field(default_factory=dict)
    trained: object = None


MODELS = {}


def register_model(model):
    """Add a :py:class:`Model` to the end of the list, or replace the one of that name. The order decides ties."""
    if model.name == "auto": raise ValueError("'auto' is the name of the choice itself.")
    MODELS[model.name] = model


def _many(problem):
    """Too many points for a dense GP."""
    return problem.simple and not problem.dense and not problem.dense_on_gpu


# first, because on average it has the smaller errors; but from very few points it is too sure of itself
register_model(Model("additive", GP,
                     lambda p: p.simple and p.dense and COMPARE_MIN_POINTS <= p.n <= ADDITIVE_MAX_POINTS,
                     {"kernel_function": "additive"}))
register_model(Model("gp", GP, lambda p: not p.simple or (p.dense and not p.dense_on_gpu)))
register_model(Model("gp_gpu", GP, lambda p: p.dense_on_gpu, {"compute_device": "gpu"}))
# its kernel is computed on the host, like the additive one, so a GPU changes little for them
register_model(Model("tabular", GP, lambda p: p.simple and p.dense, {"kernel_function": "tabular"}))
# nu = 5/2 first: where it is the worse one, its errors are up to 5% larger, against up to 24% the other way round
register_model(Model("vecchia52", VecchiaGP, _many, {"nu": 2.5}))
register_model(Model("vecchia", VecchiaGP, _many))
register_model(Model("inducing", InducingGP, lambda p: p.simple and (p.n > ADDITIVE_MAX_POINTS or not p.dense)))
register_model(Model("grid", GridGP, lambda p: p.simple and p.D == 2 and p.n >= GRID_MIN_POINTS, alone=True))
register_model(Model("sle", GP, lambda p: False, {"kernel_function": "sle"}))


def named_model(name):
    """The :py:class:`Model` of that name."""
    if name not in MODELS: raise ValueError(f"There is no model {name!r}; there are 'auto', "
                                            + ", ".join(map(repr, MODELS)) + ".")
    return MODELS[name]


def candidates(x_data, y_data, classes=None):
    """The models that suit the data by the rules, in the order of the list; only of the given ``classes``, if any."""
    problem = Problem.of(x_data, y_data)
    found = [m for m in MODELS.values() if (classes is None or m.cls in classes) and m.suits(problem)]
    return [m for m in found if m.alone][:1] or found or [MODELS["gp"]]


def _splits(n, rng):
    """Pairs (points to train on, points to predict), of at most COMPARE_POINTS points."""
    points = rng.permutation(n)[:COMPARE_POINTS]
    parts = np.array_split(points, FOLDS)
    for k in range(FOLDS if len(points) <= FOLDS_MAX_POINTS else 1):
        yield np.concatenate(parts[:k] + parts[k + 1:]), parts[k]


def _log_density(model, x, y, noise_variances, splits):
    """log N(y_i; m(x_i), v(x_i)) at every point that ``splits`` leaves out, and where the last training ended. The parts
    share most of their points, so each training goes on from the one before."""
    found, trained = [], None
    for train, test in splits:
        gp = model.build(x[train], y[train], None if noise_variances is None else noise_variances[train], trained)
        gp.train()
        trained = getattr(gp, "_trained", None)
        mean = np.reshape(gp.posterior_mean(x[test])["m(x)"], -1)
        known = noise_variances is not None
        v = np.reshape(gp.posterior_covariance(x[test], variance_only=True, add_noise=not known)["v(x)"], -1)
        if known: v = v + noise_variances[test]
        found.append(-0.5 * (np.log(2.0 * np.pi * v) + (y[test] - mean) ** 2 / v))
    found = np.concatenate(found)
    if not np.all(np.isfinite(found)): raise ArithmeticError("a prediction is not finite")
    return found, trained


def choose_model(x_data, y_data, noise_variances=None, classes=None, seed=0):
    """
    The model that suits the data: first by rules, then, if several are left, by how well they predict a part
    of the data from the rest (see the module).

    Parameters
    ----------
    x_data, y_data, noise_variances
        As for :py:class:`fvgp.GP`.
    classes : collection of types, optional
        Only models of these classes. The default is all.
    seed : int, optional
        Seed of the random parts of the data.

    Return
    ------
    choice : Choice
    """
    suitable = candidates(x_data, y_data, classes)
    n = len(x_data)
    first = suitable[0]
    if len(suitable) == 1:
        return Choice(first, f"{first.name}: the only model for this kind and number of data")
    if n < COMPARE_MIN_POINTS:
        return Choice(first, f"{first.name}: {n} points are too few for a comparison")

    y = np.reshape(np.asarray(y_data, dtype=float), -1)
    splits = list(_splits(n, np.random.default_rng(seed)))
    densities, scores, trained = {}, {}, {}
    for model in suitable:
        try:
            with warnings.catch_warnings():             # about the part of the data, not about what the user built
                warnings.simplefilter("ignore")
                found, trained[model.name] = _log_density(model, x_data, y, noise_variances, splits)
            densities[model.name] = found
            scores[model.name] = float(np.mean(densities[model.name]))
        except Exception as error:                      # one model that fails must not stop the others
            logger.debug("model choice: {} failed: {!r}", model.name, error)
            scores[model.name] = -np.inf
    best = max(scores, key=scores.get)
    if best not in densities: return Choice(first, f"{first.name}: no candidate could be compared", scores)
    for name in densities:                              # the first in the list that is as good as the best
        difference = densities[best] - densities[name]
        if np.mean(difference) <= np.std(difference) / np.sqrt(len(difference)): break
    reason = f"{name}: it predicted {len(difference)} left-out points " + \
        ("best" if name == best else f"as well as {best}, within the statistical error")
    logger.debug("model choice: {} {}", reason, scores)
    return Choice(MODELS[name], reason, scores, trained[name])


def choose_gp(x_data, y_data, noise_variances=None, model="auto", **kwargs):
    """
    Build the Gaussian process that suits the data, or the one you name.

    Parameters
    ----------
    x_data, y_data, noise_variances
        As for :py:class:`fvgp.GP`.
    model : str, optional
        "auto" (default): :py:func:`choose_model` picks. By hand: "gp", the dense :py:class:`fvgp.GP`; "gp_gpu", the
        same on a GPU; "additive", the same with the kernel for smooth functions and many inputs; "tabular", with the
        kernel for irregular data, :py:class:`fvgp.tabular.TabularKernel`; "inducing", :py:class:`fvgp.InducingGP`;
        "vecchia" and "vecchia52", :py:class:`fvgp.VecchiaGP` with a Matern kernel of smoothness 3/2 or 5/2; "grid",
        :py:class:`fvgp.GridGP`; "sle", a GP with the sparse SLE kernel; or any other name in
        ``fvgp.model_choice.MODELS``.
    kwargs
        Further arguments of the class of the model. With "auto" they mean a :py:class:`fvgp.GP`, whose arguments
        they have to be.

    Return
    ------
    gp : fvgp.GP or fvgp.VecchiaGP or fvgp.GridGP
        Not trained yet: call ``train()``, which goes on from what the comparison found. All of them have ``train``,
        ``posterior_mean``, ``posterior_covariance``, ``log_likelihood`` and ``update_gp_data``; the rest of ``GP`` needs
        a ``GP``. The hyperparameters of one do not carry over to another.
    """
    if model != "auto": return named_model(model).build(x_data, y_data, noise_variances, **kwargs)
    if kwargs: return MODELS["gp"].build(x_data, y_data, noise_variances, **kwargs)
    choice = choose_model(x_data, y_data, noise_variances)
    return choice.model.build(x_data, y_data, noise_variances, choice.trained)
