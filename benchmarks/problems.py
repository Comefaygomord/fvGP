"""The test problems: what is known about each one, how to draw its data, and how to score a prediction.

A regression problem is drawn by `draw(name, n, noise, seed)`; the same arguments give the same data in every
environment, so a result line can always be recomputed. Inputs lie in the unit cube and the outputs of the
training data have mean 0 and variance 1: every library gets the same numbers.

`noise` is the standard deviation of the noise relative to that of the function. The real data sets bring their
own noise, so for them `noise` is None and the error is measured against held-out observations.
"""
import csv
import io
import os
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TEST_POINTS = 2000


# ---- Synthetic functions on the unit cube ------------------------------------------------------------------
def forrester(x):
    return (6 * x[:, 0] - 2) ** 2 * np.sin(12 * x[:, 0] - 4)


def chirp(x):
    return np.sin(40 * x[:, 0] ** 3) * (1 - .5 * x[:, 0])


def franke(x):
    a, b = 9 * x[:, 0], 9 * x[:, 1]
    return .75 * np.exp(-((a - 2) ** 2 + (b - 2) ** 2) / 4) + .75 * np.exp(-(a + 1) ** 2 / 49 - (b + 1) / 10) + \
        .5 * np.exp(-((a - 7) ** 2 + (b - 3) ** 2) / 4) - .2 * np.exp(-(a - 4) ** 2 - (b - 7) ** 2)


def wavy(x):
    return np.sin(12 * x[:, 0] * (1 + x[:, 1])) + np.cos(25 * x[:, 1] ** 2) * x[:, 0] + \
        .3 * np.sin(60 * x[:, 0]) * np.sin(50 * x[:, 1])


def phases(x):
    """Three plateaus with a gentle slope, like a phase diagram: jumps, which no stationary kernel expects."""
    edge = x[:, 1] - .3 - .4 * np.sin(3 * x[:, 0])
    return np.where(edge < 0, 0., np.where(np.hypot(x[:, 0] - .7, x[:, 1] - .8) < .25, 2., 1.)) + .3 * x[:, 0]


def ishigami(x):
    z = np.pi * (2 * x - 1)
    return np.sin(z[:, 0]) + 7 * np.sin(z[:, 1]) ** 2 + .1 * z[:, 2] ** 4 * np.sin(z[:, 0])


def hartmann6(x):
    A = np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14], [3, 3.5, 1.7, 10, 17, 8],
                  [17, 8, .05, 10, .1, 14]])
    P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
    return sum(c * np.exp(-((x - p) ** 2 @ a)) for c, a, p in zip([1, 1.2, 3, 3.2], A, P))


def borehole(x):
    """Water flow through a borehole, eight physical parameters."""
    low = np.array([.05, 100, 63070, 990, 63.1, 700, 1120, 9855])
    high = np.array([.15, 50000, 115600, 1110, 116, 820, 1680, 12045])
    rw, r, Tu, Hu, Tl, Hl, L, Kw = (low + (high - low) * x).T
    log = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (log * (1 + 2 * L * Tu / (log * rw ** 2 * Kw) + Tu / Tl))


def friedman(x):
    """Ten inputs of which five do nothing."""
    return 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - .5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]


def field(x, seed):
    """A draw from a Gaussian process with a Matern-3/2 kernel, by random Fourier features.

    The frequencies follow the spectral density of the kernel, a multivariate t distribution with 3 degrees of
    freedom. The exact GPs of the matched track assume the right model here: what they reach is the reference.
    """
    D, features = x.shape[1], 1000
    r = np.random.default_rng([seed, 17])
    w = r.standard_normal((D, features)) / np.sqrt(r.chisquare(3, features) / 3) / (.4 * np.sqrt(D))
    phase, out = r.uniform(0, 2 * np.pi, features), np.empty(len(x))
    for i in range(0, len(x), 10000):
        out[i:i + 10000] = np.cos(x[i:i + 10000] @ w + phase).sum(1)
    return out


def mix(x, seed):
    """No GP model fits this one exactly: waves of decreasing importance, products of neighbors, and a kink
    along an oblique plane, so that neither smoothness nor the axes are right."""
    D = x.shape[1]
    r = np.random.default_rng([seed, 23])
    weight, frequency = .8 ** np.arange(D), r.uniform(2, 7, D)
    direction = r.standard_normal(D)
    direction /= np.linalg.norm(direction)
    waves = np.sin(frequency * x + r.uniform(0, 6, D)) @ weight
    products = ((x[:, :-1] - .5) * (x[:, 1:] - .5)) @ weight[1:] * 4 if D > 1 else 0.
    return waves + products + 3 * np.abs((x - .5) @ direction)


FUNCTIONS = {"forrester": (forrester, 1), "chirp": (chirp, 1), "franke": (franke, 2), "wavy": (wavy, 2),
             "phases": (phases, 2), "ishigami": (ishigami, 3), "hartmann6": (hartmann6, 6),
             "borehole": (borehole, 8), "friedman": (friedman, 10)}
FAMILIES = {"field": field, "mix": mix}     # any dimension: field5 is the field in 5-D
WHAT = {"forrester": "smooth", "chirp": "scale changes with x", "franke": "smooth", "wavy": "scale changes with x",
        "phases": "jumps", "ishigami": "strong interaction", "hartmann6": "narrow wells",
        "borehole": "physical formula", "friedman": "5 of 10 inputs do nothing",
        "field": "draw from a Matern-3/2 GP", "mix": "waves, products and an oblique kink"}


# ---- Real data ---------------------------------------------------------------------------------------------
def _terrain():
    """Elevations of the Jacksboro fault, Tennessee, 344 x 403 cells; ships with matplotlib."""
    from matplotlib import cbook
    with cbook.get_sample_data("jacksboro_fault_dem.npz") as f:
        z = f["elevation"].astype(float)
    return np.indices(z.shape).reshape(2, -1).T.astype(float), z.ravel()


def _diabetes():
    """442 patients, ten measurements, progression after one year; ships with scikit-learn."""
    from sklearn.datasets import load_diabetes
    return load_diabetes(return_X_y=True)


def _kaggle(reference, target, leave_out=()):
    """A table of a public Kaggle data set, without the lines that miss a value. Nothing is stored in the
    repository because the terms differ from one data set to the next."""
    def read():
        request = urllib.request.Request(f"https://www.kaggle.com/api/v1/datasets/download/{reference}",
                                         headers={"User-Agent": "Mozilla/5.0"})
        for pause in (15, 45, None):
            try:
                with urllib.request.urlopen(request, timeout=60) as answer: archive = zipfile.ZipFile(io.BytesIO(answer.read()))
                break
            except urllib.error.HTTPError as e:     # 429: too many requests
                if e.code != 429 or pause is None: raise
                time.sleep(pause)
        file = next(name for name in archive.namelist() if name.endswith(".csv"))
        lines = list(csv.reader(io.TextIOWrapper(archive.open(file), "utf-8-sig")))
        names = [name.strip() for name in lines[0]]
        keep = [i for i, name in enumerate(names) if name not in leave_out]
        table = np.array([[float(line[i].strip() or "nan") for i in keep] for line in lines[1:]])
        table, at = table[np.isfinite(table).all(1)], [names[i] for i in keep].index(target)
        return np.delete(table, at, axis=1), table[:, at]
    return read


def _hugging_face(name):
    """A table of the benchmark of Grinsztajn, Oyallon and Varoquaux (https://arxiv.org/abs/2207.08815), chosen by
    them because trees do well there. The last column is the output."""
    def read():
        url = f"https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/main/reg_num/{name}.csv"
        with urllib.request.urlopen(url, timeout=60) as answer:
            table = np.array([line.split(",") for line in answer.read().decode().split()[1:]], dtype=float)
        return table[:, :-1], table[:, -1]
    return read


# name: (how to read it, inputs, lines)
REAL = {"terrain": (_terrain, 2, 138632), "diabetes": (_diabetes, 10, 442),
        "airfoil": (_kaggle("fedesoriano/airfoil-selfnoise-dataset", "SSPL"), 5, 1503),
        "concrete": (_kaggle("elikplim/concrete-compressive-strength-data-set", "concrete_compressive_strength"), 8, 1030),
        "wine": (_kaggle("uciml/red-wine-quality-cortez-et-al-2009", "quality"), 11, 1599),
        "powerplant": (_kaggle("rinichristy/combined-cycle-power-plant-data-set-uci-data", "PE"), 4, 9568),
        "california": (_kaggle("camnugent/california-housing-prices", "median_house_value", ("ocean_proximity",)),
                       8, 20433),
        "elevators": (_hugging_face("elevators"), 16, 16599), "pol": (_hugging_face("pol"), 26, 15000),
        "ailerons": (_hugging_face("Ailerons"), 33, 13750), "miami": (_hugging_face("MiamiHousing2016"), 13, 13932),
        "diamonds": (_hugging_face("diamonds"), 6, 53940), "house16": (_hugging_face("house_16H"), 16, 22784)}


def _add_own_data():
    """Every file data/NAME.npz with the arrays x (V, D) and y (V) is a problem called NAME."""
    for file in sorted(os.listdir(DATA)) if os.path.isdir(DATA) else []:
        name, extension = os.path.splitext(file)
        if extension != ".npz" or name in REAL: continue
        with np.load(os.path.join(DATA, file)) as f: V, D = f["x"].shape
        REAL[name] = (None, D, V)


_add_own_data()


def _family(name):
    head = name.rstrip("0123456789")
    return (head, int(name[len(head):])) if head in FAMILIES and name != head else None


def dimension(name):
    if name in FUNCTIONS: return FUNCTIONS[name][1]
    if name in REAL: return REAL[name][1]
    if _family(name): return _family(name)[1]
    raise KeyError(f"unknown problem {name!r}")


def size(name):
    """The number of points that a real data set has, None for a function."""
    return REAL[name][2] if name in REAL else None


def is_real(name): return name in REAL


def load(name):
    """A real data set, kept in data/ after its first use."""
    path = os.path.join(DATA, name + ".npz")
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        x, y = REAL[name][0]()
        if x.shape != (REAL[name][2], REAL[name][1]): raise ValueError(f"{name} is not the expected table: {x.shape}")
        np.savez_compressed(path, x=x, y=y)
    with np.load(path) as f:
        return f["x"], f["y"]


def draw(name, n, noise, seed):
    """Training inputs and outputs, test inputs, and the test values to compare with.

    Returns x, y, x_test, f_test (without noise; the observations for real data), y_test (observations).
    """
    rng = np.random.default_rng([seed, 5])
    if is_real(name):
        x, y = load(name)
        tests = min(TEST_POINTS, len(x) // 5)
        if n > len(x) - tests: raise ValueError(f"{name} has only {len(x) - tests} training points")
        spread = np.ptp(x, axis=0)
        x = (x - x.min(0)) / np.where(spread > 0, spread, 1.)
        pick = rng.permutation(len(x))
        train, test = pick[:n], pick[-tests:]
        f = y = (y - y[train].mean()) / y[train].std()
        return x[train], y[train], x[test], f[test], y[test]
    D = dimension(name)
    x = rng.random((n + TEST_POINTS, D))
    if name in FUNCTIONS: f = FUNCTIONS[name][0](x)
    else: f = FAMILIES[_family(name)[0]](x, seed)
    y = f + noise * f.std() * rng.standard_normal(len(f))
    center, scale = y[:n].mean(), y[:n].std()
    f, y = (f - center) / scale, (y - center) / scale
    return x[:n], y[:n], x[n:], f[n:], y[n:]


def score(mean, variance, f, y):
    """Errors of a prediction. `variance` is that of a new noisy observation, or None.

    rmse    against the true function, in units of the standard deviation of the training outputs
    nlpd    negative log predictive density of new observations: punishes wrong error bars, lower is better
    crps    the same idea, less sensitive to a few outliers, lower is better
    cover95 share of the new observations inside their 95% interval: should be 0.95
    """
    from scipy.stats import norm
    mean = np.asarray(mean, float).ravel()
    if mean.shape != f.shape or not np.all(np.isfinite(mean)): raise ArithmeticError("the prediction is not finite")
    out = {"rmse": float(np.sqrt(np.mean((mean - f) ** 2)))}
    if variance is None: return out
    variance = np.asarray(variance, float).ravel()
    if not np.all(variance > 0): raise ArithmeticError("a predicted variance is not positive")
    sd = np.sqrt(variance)
    z = (y - mean) / sd
    out["nlpd"] = float(np.mean(.5 * np.log(2 * np.pi * variance) + .5 * z ** 2))
    out["crps"] = float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
    out["cover95"] = float(np.mean(np.abs(z) < 1.96))
    return out


# ---- Optimization: functions to maximize -------------------------------------------------------------------
def _branin(x):
    a, b = 15 * x[:, 0] - 5, 15 * x[:, 1]
    return -((b - 5.1 / (4 * np.pi ** 2) * a ** 2 + 5 / np.pi * a - 6) ** 2 +
             10 * (1 - 1 / (8 * np.pi)) * np.cos(a) + 10)


def _needle(x):
    """A narrow summit beside a wide and lower hill."""
    return np.exp(-((x - [.23, .71]) ** 2).sum(1) / (2 * .05 ** 2)) + \
        .7 * np.exp(-((x - [.7, .3]) ** 2).sum(1) / (2 * .2 ** 2))


def _rosenbrock(x):
    z = 3 * x - 1
    return -np.log1p((100 * (z[:, 1:] - z[:, :-1] ** 2) ** 2 + (1 - z[:, :-1]) ** 2).sum(1))


def _ackley(x):     # maximum at 0, in the units of the usual domain
    return 20 * np.exp(-.2 * np.sqrt((x ** 2).mean(1))) + np.exp(np.cos(2 * np.pi * x).mean(1)) - 20 - np.e


def _levy(x):
    w = 1 + x / 4   # maximum at 0
    return -(np.sin(np.pi * w[:, 0]) ** 2 + ((w[:, :-1] - 1) ** 2 *
             (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2)).sum(1) +
             (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2))


# name: (function, dimension, highest value, half-width of the domain if the maximum is moved for each seed)
TARGETS = {"branin": (_branin, 2, -0.39788736, None), "needle": (_needle, 2, None, None),
           "rosenbrock4": (_rosenbrock, 4, 0., None), "ackley5": (_ackley, 5, 0., 5.),
           "hartmann6": (hartmann6, 6, 3.32236801, None), "levy10": (_levy, 10, 0., 5.)}


class Target:
    """A function to maximize on the unit cube, scaled so that its maximum is 0 and its average value -1.

    The value of a point is then minus its regret: 1 is no better than a random point, 0 is the maximum. The
    maximum of ackley5 and levy10 is moved for every seed, otherwise a method that likes the center would win.
    `noise` is the standard deviation of the noise in units of the spread of the function.
    """
    def __init__(self, name, noise, seed):
        self.function, self.D, best, self.width = TARGETS[name]
        rng = np.random.default_rng([seed, 11])
        self.optimum = rng.uniform(.2, .8, self.D)
        values = self._raw(np.random.default_rng(0).random((20000, self.D)))
        if best is None: best = float(self._raw(np.array([[.23, .71]]))[0])
        self.best, self.scale = best, best - values.mean()
        self.noise_sd = noise * values.std() / self.scale
        self.rng = np.random.default_rng([seed, 13])

    def _raw(self, x):
        return self.function(x if self.width is None else 2 * self.width * (x - self.optimum))

    def value(self, x): return (self._raw(np.atleast_2d(x)) - self.best) / self.scale

    def measure(self, x):
        v = self.value(x)
        return v + self.noise_sd * self.rng.standard_normal(len(v))
