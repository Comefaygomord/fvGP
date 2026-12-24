"""From how many points on is SLE better than the default dense Matern kernel?

    python dev/sle_crossover.py time DIM N [N ...]        # one likelihood of each; nothing else running
    python dev/sle_crossover.py step DIM N [N ...]        # likelihood + gradient, one training step
    python dev/sle_crossover.py train DIM N [N ...]       # GP.train() with one start, and its steps
    python dev/sle_crossover.py accuracy [--seeds 2] [--out crossover.jsonl]
    python dev/sle_crossover.py table crossover.jsonl

`accuracy` compares, on the same data: the Matern kernel on all n points (up to 8000), SLE
(SLEKernel(neighbors=10), 50 nonzeros per row, sparse LU) on all n, and the Matern kernel on random
subsets, which is what someone who cannot afford the dense GP would do otherwise.
The Matern kernel is trained on 1000 points. SLE is trained on up to 2000 and refined on all n.
"""
import os
import sys

# one thread per process for the accuracy runs, all cores for the timings; set before the import of
# sle_landmark_benchmark, which would otherwise leave scipy's own OpenBLAS with one thread
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1" if "accuracy" in sys.argv else str(os.cpu_count()))
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sle_comparison import cap_radius, train  # noqa: E402
from sle_landmark_benchmark import NOISE, PROBLEMS, clusters_2d, hartmann_6d, ishigami_3d  # noqa: E402

from fvgp import GP  # noqa: E402
from fvgp.sle import SLEKernel  # noqa: E402


def rough_2d(n, m, rng):
    """2-D: 400 random waves with amplitudes falling like those of a Matern 1/2 field."""
    waves = np.random.default_rng(7)
    k = waves.standard_t(1, size=(400, 1)) * 6 * (lambda a: np.c_[np.cos(a), np.sin(a)])(waves.uniform(0, np.pi, 400))
    phase = waves.uniform(0, 2 * np.pi, 400)
    def f(x): return np.cos(x @ k.T + phase).sum(1) / np.sqrt(200)
    return rng.uniform(size=(n, 2)), rng.uniform(size=(m, 2)), f


CASES = {"1d": PROBLEMS["1d"], "2d": clusters_2d, "2d rough": rough_2d, "3d": ishigami_3d, "6d": hartmann_6d}
SIZES = {"1d": (1000, 2000, 4000, 8000, 16000, 32000), "2d": (1000, 2000, 4000, 8000, 16000, 32000),
         "2d rough": (1000, 2000, 4000, 8000, 16000, 32000), "3d": (1000, 2000, 4000, 8000, 16000),
         "6d": (1000, 2000, 4000, 8000)}


def radius_for(kernel, x):
    probe = x[:300]
    return cap_radius(lambda r: kernel(probe, x, np.array([1., 1., 1., r])).nnz / len(probe), 1e-3, 1e2)


def scores(gp, xt, truth, observed, noise, scale):
    mean = gp.posterior_mean(xt)["m(x)"]
    var = gp.posterior_covariance(xt, variance_only=True)["v(x)"] + noise
    z = (observed - mean) / np.sqrt(var)
    return dict(nrmse=float(np.sqrt(np.mean((mean - truth) ** 2)) / scale), coverage=float(np.mean(np.abs(z) < 1.96)),
                nlpd=float(np.mean(0.5 * z ** 2 + 0.5 * np.log(2 * np.pi * var / scale ** 2))))


def run(case, seed, model, log):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    x, xt, f = CASES[case](max(SIZES[case]), 500, rng)
    truth = f(xt)
    scale = np.std(truth)
    noise = (NOISE * scale) ** 2
    y = f(x) + np.sqrt(noise) * rng.standard_normal(len(x))
    observed = truth + np.sqrt(noise) * rng.standard_normal(len(xt))
    results, variance = [], np.var(y)

    def gp_on(n, h, **kwargs):
        return GP(x[:n], y[:n], h, np.full(n, noise), prior_mean_function=lambda a, h: np.full(len(a), np.mean(y[:n])),
                  **kwargs)
    if model == "matern":
        bounds = np.array([[1e-2 * variance, 1e2 * variance]] + [[1e-2, 1e1]] * x.shape[1])
        h, _ = train(gp_on(1000, np.exp(np.log(bounds).mean(axis=1))), bounds)
        for n in (250, 500, 1000, 2000, 4000, 8000):
            results.append(dict(case=case, seed=seed, model=model, n=n,
                                **scores(gp_on(n, h), xt, truth, observed, noise, scale)))
            with open(log, "a") as file: file.write(json.dumps(results[-1]) + "\n")
        return results
    start = None
    for n in SIZES[case]:
        kernel = SLEKernel(neighbors=10).for_data(x[:n])
        cap = radius_for(kernel, x[:n])
        bounds = np.array([[1e-2 * variance, 1e3 * variance], [5e-2, 5e2], [1e-1, 1e1], [0.4 * cap, cap]])
        h = np.exp(np.log(bounds).mean(axis=1)) if start is None else np.clip(start, bounds[:, 0], bounds[:, 1])
        gp = gp_on(n, h, kernel_function=kernel, linalg_mode="sparseLU")
        if n <= 2000: h, _ = train(gp, bounds)
        else:       # a few steps from the optimum for fewer points
            from scipy.optimize import minimize
            r = minimize(lambda u: -float(gp.log_likelihood(np.exp(u))), np.log(h), method="L-BFGS-B",
                         bounds=np.log(bounds), options={"eps": 1e-4, "maxfun": 20})
            h = np.exp(r.x)
        gp.set_hyperparameters(h)
        start = h
        results.append(dict(case=case, seed=seed, model=model, n=n, hyperparameters=h.tolist(),
                            **scores(gp, xt, truth, observed, noise, scale)))
        with open(log, "a") as file: file.write(json.dumps(results[-1]) + "\n")
    return results


def timing(dim, sizes):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    for n in sizes:
        x, seconds = rng.uniform(size=(n, dim)), {}
        kernel = SLEKernel(neighbors=10).for_data(x)
        for name, h, kwargs in (
                ("matern", np.r_[1., np.full(dim, .3)], {}),
                ("sle", np.array([1., 1., 1., radius_for(kernel, x)]),
                 dict(kernel_function=kernel, linalg_mode="sparseLU"))):
            if name == "matern" and n > 12000: continue
            gp = GP(x, np.sin(6 * x[:, 0]), h, np.full(n, .01), **kwargs)
            start = time.perf_counter()
            gp.log_likelihood(h * 1.01)
            seconds[name] = round(time.perf_counter() - start, 3)
        print(json.dumps(dict(dim=dim, n=n, **seconds)), flush=True)


def by_name(dim, sizes, full):
    """The two kernels as GP builds them, on the 2 or 3 waves of a function of the first and last input."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    for n in sizes:
        x = rng.uniform(size=(n, dim))
        y = np.sin(8 * x[:, 0]) + np.cos(6 * x[:, -1]) + .1 * rng.standard_normal(n)
        for name in ("sle", "matern"):
            h = None if name == "sle" else np.r_[np.var(y), np.full(dim, .5)]
            gp = GP(x, y, h, np.full(n, .01), kernel_function=name)
            h, likelihood = gp.hyperparameters.copy(), gp.marginal_likelihood
            # the largest radius, where training ends up: 50 nonzeros per row
            if name == "sle": h[3] = gp._get_default_hyperparameter_bounds()[3, 1]
            start = time.perf_counter()
            likelihood.neg_log_likelihood(h)
            middle = time.perf_counter()
            likelihood.neg_log_likelihood_gradient(h)
            row = dict(dim=dim, n=n, model=name, likelihood=round(middle - start, 3),
                       gradient=round(time.perf_counter() - middle, 3))
            if full:
                steps, original = [0], likelihood.neg_log_likelihood_gradient

                def counted(*args, **kwargs):
                    steps[0] += 1
                    return original(*args, **kwargs)
                likelihood.neg_log_likelihood_gradient = counted
                start = time.perf_counter()
                gp.train(method="local", n_restarts=1)
                row.update(train=round(time.perf_counter() - start, 1), steps=steps[0])
            print(json.dumps(row), flush=True)
            del gp, likelihood


def table(results):
    for case in CASES:
        print(f"\n{case}: error / std, coverage (mean over seeds)")
        for model in ("matern", "sle"):
            rows = [r for r in results if (r["case"], r["model"]) == (case, model)]
            print(f"  {model:7s}" + "  ".join(
                f"n={n}: {np.mean([r['nrmse'] for r in rows if r['n'] == n]):.3f} "
                f"({np.mean([r['coverage'] for r in rows if r['n'] == n]):.2f})"
                for n in sorted({r["n"] for r in rows})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("time", "step", "train", "accuracy", "table"))
    parser.add_argument("arguments", nargs="*")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--out", default="crossover.jsonl")
    o = parser.parse_args()
    if o.what == "time": timing(int(o.arguments[0]), list(map(int, o.arguments[1:])))
    elif o.what in ("step", "train"):
        by_name(int(o.arguments[0]), list(map(int, o.arguments[1:])), o.what == "train")
    elif o.what == "table": table([json.loads(line) for line in open(o.arguments[0])])
    else:
        with ProcessPoolExecutor(os.cpu_count()) as pool:
            jobs = [pool.submit(run, c, s, m, o.out) for s in range(o.seeds) for m in ("matern", "sle") for c in CASES]
            for job in as_completed(jobs):
                if job.exception(): print("FAILED", repr(job.exception())[:200], flush=True)
        table([json.loads(line) for line in open(o.out)])
