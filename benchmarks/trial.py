"""One trial in a process of its own: `python trial.py '{...}' result.json`. Started by bench.py."""
import json
import sys
import time
import traceback
import warnings

import numpy as np
import problems
from methods import METHODS, Unsupported


def peak_memory():
    """The most memory this process has held so far, in GB."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    except ImportError:     # Windows
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e9


def regression(t, run):
    x, y, x_test, f, observed = problems.draw(t["problem"], t["n"], t["noise"], t["seed"])
    steps = run(x, y, t["threads"])
    next(steps)                                     # imports, not timed
    out = {"mem_before_gb": peak_memory()}
    start = time.perf_counter()
    predict = next(steps)
    out["train_s"] = time.perf_counter() - start
    start = time.perf_counter()
    mean, variance = predict(x_test)
    out["predict_s"] = time.perf_counter() - start
    return {**out, **problems.score(mean, variance, f, observed)}


def _loop(steps, measure, n):
    """Run a gpCAM-like loop for n points: the points and the seconds spent on choosing each of them."""
    points, seconds, value = [], [], None
    for _ in range(n):
        start = time.perf_counter()
        point = np.asarray(steps.send(value), float).reshape(1, -1)
        seconds.append(time.perf_counter() - start)
        points.append(point)
        value = measure(point)
    return np.concatenate(points), seconds


def _start(D, seed): return np.random.default_rng([seed, 7]).random((2 * D + 2, D))


def optimization(t, run):
    target = problems.Target(t["problem"], t["noise"], t["seed"])
    x = _start(target.D, t["seed"])
    y, measured = target.measure(x), []

    def measure(point):
        measured.append(target.measure(point))
        return measured[-1]
    points, seconds = _loop(run(x, y, t["seed"]), measure, t["n"])
    regret = -target.value(np.r_[x, points])
    observed = np.r_[y, np.concatenate(measured)]
    return {"regret": float(regret.min()), "regret_picked": float(regret[np.argmax(observed)]),
            "curve": np.minimum.accumulate(regret)[len(x) - 1:].round(6).tolist(),
            "train_s": float(np.sum(seconds)), "ask_s": float(np.median(seconds))}


def mapping(t, run):
    """Choose points one by one, then judge the points, not the model: the same scikit-learn GP is fitted to
    those of every method, and its error over the whole domain is the score."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    D, name, seed = problems.dimension(t["problem"]), t["problem"], t["seed"]
    grid = np.random.default_rng(0).random((problems.TEST_POINTS, D))
    raw = problems.FUNCTIONS[name][0]
    truth = raw(grid)
    center, scale = truth.mean(), truth.std()
    noise = np.random.default_rng([seed, 13])
    def measure(x): return (raw(x) - center) / scale + t["noise"] * noise.standard_normal(len(x))
    x = _start(D, seed)
    y, measured = measure(x), []

    def record(point):
        measured.append(measure(point))
        return measured[-1]
    points, seconds = _loop(run(x, y, seed), record, t["n"])
    points, values = np.r_[x, points], np.r_[y, np.concatenate(measured)]

    def error(k):
        kernel = ConstantKernel(1.) * Matern([.3] * D, (1e-2, 1e2), nu=1.5) + WhiteKernel(.01, (1e-6, 1.))
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0)
        gp.fit(points[:k], values[:k])
        return float(np.sqrt(np.mean((gp.predict(grid) - (truth - center) / scale) ** 2)))
    return {"rmse": error(len(points)), "rmse_half": error(len(x) + t["n"] // 2),
            "train_s": float(np.sum(seconds)), "ask_s": float(np.median(seconds))}


if __name__ == "__main__":
    trial, warnings_seen = json.loads(sys.argv[1]), []
    warnings.simplefilter("always")
    warnings.showwarning = lambda message, category, *a, **k: warnings_seen.append(f"{category.__name__}: {message}")
    try:
        suite = {"regression": regression, "optimization": optimization, "mapping": mapping}[trial["suite"]]
        result = {"status": "ok", **suite(trial, METHODS[trial["method"]]["run"])}
    except Unsupported as e: result = {"status": "unsupported", "error": str(e)}
    except MemoryError as e: result = {"status": "memory", "error": str(e)[:300]}
    except Exception as e:
        # torch reports a full memory as a RuntimeError
        full = "can't allocate memory" in str(e) or "not enough memory" in str(e)
        where = traceback.extract_tb(e.__traceback__)[-1]
        result = {"status": "memory" if full else "error",
                  "error": f"{type(e).__name__}: {str(e)[:300]} ({where.filename}:{where.lineno})"}
    result["mem_gb"] = peak_memory()
    result["warnings"] = list(dict.fromkeys(w[:160] for w in warnings_seen))[:5]
    with open(sys.argv[2], "w", encoding="utf-8") as f: json.dump(result, f)
