"""Landmark rules for fvgp.sle.SLEKernel at EQUAL numbers of landmarks, in accuracy, calibration and time.

    python dev/sle_comparison.py accuracy [--n 1000] [--seeds 5] [--problems 1d,2d,...] [--out accuracy.json]
    python dev/sle_comparison.py time DIM N [--out time_DIM_N.json]        # nothing else running
    python dev/sle_comparison.py table accuracy.json
    python dev/sle_comparison.py summary accuracy.json [time_2_20000.json ...]

Every rule gets m = n/2, n/4 and n/8 landmarks and the same limit of 50 nonzeros per row of S, one
radius for all dimensions, the same optimizer and the same number of evaluations at most. `+knn`
multiplies the radius of each landmark by the distance to its 10th nearest data point, so supports are
wide where data is thin. The problems are those of sle_landmark_benchmark.py.

`accuracy` also records two scores computed without test data, the log marginal likelihood and the
leave-one-out predictive density, to see whether they pick the right rule by themselves.
`time` fixes the hyperparameters and measures the steps one at a time, in one process.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sle_landmark_benchmark import NOISE, PROBLEMS  # noqa: E402

from fvgp import GP, sle  # noqa: E402
from fvgp.kernels import wendland_anisotropic_gp2Scale_cpu  # noqa: E402

PER_ROW = 50
NEIGHBORS = 10
RULES = ["farthest", "farthest+knn", "kmeans++", "cover", "kmeans", "random"]
MODELS = ["matern", "wendland", "all", "all+knn"] + [f"{rule}/{k}" for k in (2, 4, 8) for rule in RULES]


def kmeanspp_landmarks(x, m, distance=None, seed=0):
    """Each new landmark is drawn with probability proportional to the squared distance to those before:
    between random (follows the data) and farthest-point (covers it). Any input space."""
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(x)))]
    nearest = sle._distances(x, x[chosen], distance)[:, 0]
    while len(chosen) < m:
        chosen.append(int(rng.choice(len(x), p=nearest ** 2 / np.sum(nearest ** 2))))
        nearest = np.minimum(nearest, sle._distances(x, x[chosen[-1:]], distance)[:, 0])
    return x[chosen]


def cover_with(x, m, distance=None):
    """Cover landmarks with the spacing that gives about m of them."""
    low, high = 0.0, float(np.max(sle._distances(x, x[:1], distance)))
    for _ in range(12):
        middle = 0.5 * (low + high)
        z = sle.cover_landmarks(x, middle, distance=distance)
        if len(z) > m: low = middle
        else: high = middle
    return z


class KnnSLEKernel(sle.SLEKernel):
    """One radius r s_l per landmark, s_l the distance from z_l to its k-th nearest data point."""
    def __init__(self, landmarks, x, distance=None):
        super().__init__(landmarks, distance=distance)
        if distance is None: self.scale = cKDTree(x).query(landmarks, k=[NEIGHBORS + 1])[0][:, 0]
        else: self.scale = np.partition(distance(landmarks, x), NEIGHBORS, axis=1)[:, NEIGHBORS]

    def _embed(self, x, h):
        support = h[3] * self.scale
        if self.distance is None:
            near = cKDTree(x).query_ball_point(self.landmarks, support)
            j = np.repeat(np.arange(len(near)), [len(a) for a in near])
            i = np.concatenate([np.asarray(a, int) for a in near])
            u = np.sum((x[i] - self.landmarks[j]) ** 2, axis=1) / support[j] ** 2
        else:
            u = (self.distance(x, self.landmarks) / support) ** 2
            i, j = np.nonzero(u < 1.0)
            u = u[i, j]
        inside = u < 1.0
        phi = sp.csr_matrix((np.exp(h[2] - h[2] / (1.0 - u[inside])), (i[inside], j[inside])),
                            shape=(len(x), len(self.landmarks)))
        return phi, np.asarray(phi.multiply(phi).sum(axis=1)).ravel()


def make_kernel(model, x, distance, seed):
    rule, _, k = model.partition("/")
    rule, _, knn = rule.partition("+knn") if rule.endswith("+knn") else (rule, "", None)
    m = len(x) // int(k or 1)
    z = {"all": lambda: x, "farthest": lambda: sle.farthest_point_landmarks(x, m, distance, seed),
         "kmeans++": lambda: kmeanspp_landmarks(x, m, distance, seed), "cover": lambda: cover_with(x, m, distance),
         "kmeans": lambda: sle.kmeans_landmarks(x, m, seed), "random": lambda: sle.random_landmarks(x, m, seed)}[rule]()
    if knn is not None: return KnnSLEKernel(z, x, distance)
    return sle.SLEKernel(z, distance=distance)


def cap_radius(per_row, low, high):
    """The largest radius with at most PER_ROW nonzeros per row."""
    for _ in range(25):
        middle = np.sqrt(low * high)
        if per_row(middle) > PER_ROW: high = middle
        else: low = middle
    return low


def train(gp, bounds, starts=2, max_evaluations=250):
    """L-BFGS-B on the logarithms, forward differences: the same for every model."""
    count = [0]

    def loss(u):
        count[0] += 1
        try: value = -gp.log_likelihood(np.exp(u))
        except Exception: return 1e10
        return float(value) if np.isfinite(value) else 1e10
    b, best = np.log(bounds), None
    for fraction in (0.5, 0.85)[:starts]:
        u0 = b[:, 0] + fraction * (b[:, 1] - b[:, 0])
        u0[0] = b[0].mean()
        r = minimize(loss, u0, method="L-BFGS-B", bounds=b, options={"eps": 1e-4, "maxfun": max_evaluations})
        if best is None or r.fun < best.fun: best = r
    return np.exp(best.x), count[0]


def run(problem, model, seed, n, m=500):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    x, xt, f = PROBLEMS[problem](n, m, rng)
    distance, truth = getattr(f, "distance", None), f(xt)
    scale = np.std(truth)
    noise = (NOISE * scale) ** 2
    y = f(x) + np.sqrt(noise) * rng.standard_normal(n)
    observed = truth + np.sqrt(noise) * rng.standard_normal(m)
    dim, variance, start = x.shape[1], np.var(y), time.perf_counter()
    sle_model = model not in ("matern", "wendland")
    if not sle_model:
        if distance is not None: x, xt, dim = f.positions[x[:, 0].astype(int)], f.positions[xt[:, 0].astype(int)], 2
        kernel = wendland_anisotropic_gp2Scale_cpu if model == "wendland" else None
        bounds = np.array([[1e-2 * variance, 1e2 * variance]] + [[1e-2, 1e1]] * dim)
        if kernel is not None:
            cap = cap_radius(lambda r: np.sum(kernel(x, x, np.r_[1., np.full(dim, r)]) > 0.) / n, 1e-3, 1e1)
            # a single radius, the kernel's anisotropy unused: the limit on nonzeros then holds for every trial
            bounds = np.array([bounds[0], [0.1 * cap, cap]])
            kernel = isotropic_wendland
    else:
        kernel = make_kernel(model, x, distance, seed)
        cap = cap_radius(lambda r: kernel(x, x, np.array([1., 1., 1., r])).nnz / n, 1e-3, 1e2)
        bounds = np.array([[1e-2 * variance, 1e2 * variance], [5e-2, 5e1], [1e-1, 1e1], [0.4 * cap, cap]])
    h0 = np.exp(np.log(bounds).mean(axis=1))
    gp = GP(x, y, init_hyperparameters=h0, noise_variances=np.full(n, noise), kernel_function=kernel,
            prior_mean_function=lambda a, h: np.full(len(a), np.mean(y)))
    h, evaluations = train(gp, bounds)
    gp.set_hyperparameters(h)
    seconds = time.perf_counter() - start
    mean = gp.posterior_mean(xt)["m(x)"]
    var = gp.posterior_covariance(xt, variance_only=True)["v(x)"] + noise
    z = (observed - mean) / np.sqrt(var)
    full = kernel.full(x, x, h) if sle_model else np.asarray(sp.csr_matrix(gp.K).todense())
    inverse = np.linalg.inv(full + noise * np.eye(n))
    loo_var = 1.0 / np.diag(inverse)
    loo = (inverse @ (y - np.mean(y))) * loo_var
    result = dict(problem=problem, model=model, seed=seed, n=n, seconds=seconds, evaluations=evaluations,
                  nrmse=float(np.sqrt(np.mean((mean - truth) ** 2)) / scale),
                  nlpd=float(np.mean(0.5 * z ** 2 + 0.5 * np.log(2 * np.pi * var / scale ** 2))),
                  coverage=float(np.mean(np.abs(z) < 1.96)), logml=float(gp.log_likelihood()),
                  loo=float(np.mean(0.5 * loo ** 2 / loo_var + 0.5 * np.log(2 * np.pi * loo_var / scale ** 2))),
                  per_row=float(sp.csr_matrix(gp.K).nnz / n), hyperparameters=h.tolist())
    if sle_model:
        result.update(landmarks=len(kernel.landmarks), uncovered=float(np.mean(kernel._embed(xt, h)[1] == 0.)))
    return result


def isotropic_wendland(x1, x2, h):
    return wendland_anisotropic_gp2Scale_cpu(x1, x2, np.r_[h[0], np.full(np.shape(x1)[1], h[1])])


def timing(dim, n, out):
    """Seconds for: choosing landmarks, S, one likelihood, one tell() of 100 points; median of 3 for the first three."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(n + 100, dim))
    y = np.sin(6 * x[:, 0]) + np.cos(5 * x[:, -1])
    probe, results = x[:300], []
    for model in [m for m in MODELS if m not in ("matern", "wendland")]:
        start = time.perf_counter()
        kernel = make_kernel(model, x[:n], None, 0)
        choose = time.perf_counter() - start
        r = cap_radius(lambda r: kernel(probe, x[:n], np.array([1., 1., 1., r])).nnz / 300, 1e-3, 1e2)
        h = np.array([1., 1., 1., r])
        gp = GP(x[:n], y[:n], h, np.full(n, .01), kernel_function=kernel, linalg_mode="sparseLU")
        seconds = {}
        for name, step in (("S", lambda: kernel(x[:n], x[:n], h)),
                           ("likelihood", lambda: gp.log_likelihood(h * 1.001))):
            t = []
            for _ in range(3):
                start = time.perf_counter()
                step()
                t.append(time.perf_counter() - start)
            seconds[name] = float(np.median(t))
        fill = float((gp.kv.LU_factor.L.nnz + gp.kv.LU_factor.U.nnz) / gp.K.nnz)
        start = time.perf_counter()
        gp.update_gp_data(x[n:], y[n:], noise_variances_new=np.full(100, .01))
        results.append(dict(dim=dim, n=n, model=model, choose=choose, fill=fill, landmarks=len(kernel.landmarks),
                            tell=time.perf_counter() - start, per_row=gp.K.nnz / gp.K.shape[0], **seconds))
        print(json.dumps(results[-1]), flush=True)
        json.dump(results, open(out, "w"))


def table(results):
    for key in ("nrmse", "nlpd", "coverage", "uncovered", "per_row", "evaluations"):
        print(f"\n{key}, median over seeds\n{'':14s}" + "".join(f"{p:>9s}" for p in PROBLEMS))
        for model in MODELS:
            row = ""
            for problem in PROBLEMS:
                v = [r[key] for r in results if (r["problem"], r["model"]) == (problem, model) and key in r]
                row += f"{np.median(v):9.3g}" if v else f"{'-':>9s}"
            print(f"{model:14s}{row}")


def summary(results, times):
    """One line per model over the Euclidean problems (k-means cannot do the graph): the geometric mean of
    error / smallest error of any SLE model on the same data, the mean NLPD, the worst median coverage and
    the time of one likelihood relative to "all". Then the choice by a score that needs no test data."""
    cases = {}
    for r in results:
        if r["model"] not in ("matern", "wendland"): cases.setdefault((r["problem"], r["seed"]), {})[r["model"]] = r
    euclidean = {c: v for c, v in cases.items() if c[0] != "graph"}
    print(f"{'':15s}{'error ratio':>12s}{'mean NLPD':>11s}{'worst cov.':>11s}  likelihood time / all")
    for model in MODELS[2:]:
        ratio = [np.log(v[model]["nrmse"] / min(a["nrmse"] for a in v.values())) for v in euclidean.values()]
        nlpd = [v[model]["nlpd"] for v in euclidean.values()]
        coverage = [np.median([v[model]["coverage"] for c, v in euclidean.items() if c[0] == p])
                    for p in PROBLEMS if p != "graph"]
        relative = [next(t["likelihood"] for t in f if t["model"] == model) / f[0]["likelihood"] for f in times]
        print(f"{model:15s}{np.exp(np.mean(ratio)):12.2f}{np.mean(nlpd):11.2f}{min(coverage):11.2f}  "
              + " ".join(f"{t:5.2f}" for t in relative))
    print("\nchoosing the model per data set: error ratio, mean NLPD, how often it takes the most accurate one")
    for name, best in (("marginal likelihood", lambda v: max(v.values(), key=lambda a: a["logml"])),
                       ("leave-one-out", lambda v: min(v.values(), key=lambda a: a["loo"])),
                       ("oracle", lambda v: min(v.values(), key=lambda a: a["nrmse"]))):
        picks = [(best(v), min(a["nrmse"] for a in v.values())) for v in cases.values()]
        print(f"{name:20s}{np.exp(np.mean([np.log(p['nrmse'] / b) for p, b in picks])):8.2f}"
              f"{np.mean([p['nlpd'] for p, _ in picks]):8.2f}{np.mean([p['nrmse'] == b for p, b in picks]):8.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("accuracy", "time", "table", "summary"))
    parser.add_argument("arguments", nargs="*")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--problems", default=",".join(PROBLEMS))
    parser.add_argument("--out")
    o = parser.parse_args()
    if o.what == "table":
        table(json.load(open(o.arguments[0])))
    elif o.what == "summary":
        summary(json.load(open(o.arguments[0])), [json.load(open(a)) for a in o.arguments[1:]])
    elif o.what == "time":
        d, n = map(int, o.arguments)
        timing(d, n, o.out or f"time_{d}_{n}.json")
    else:
        jobs = [(p, m, s, o.n) for s in range(o.seeds) for p in o.problems.split(",") for m in MODELS
                if not (p == "graph" and m.startswith("kmeans/"))]
        results, began = [], time.time()
        with ProcessPoolExecutor(os.cpu_count()) as pool:
            futures = {pool.submit(run, *job): job for job in jobs}
            for future in as_completed(futures):
                try: results.append(future.result())
                except Exception as e: print("FAILED", futures[future], type(e).__name__, str(e)[:200], flush=True)
                json.dump(results, open(o.out or "accuracy.json", "w"))
                print(f"{len(results)}/{len(jobs)} {time.time() - began:.0f} s", flush=True)
        table(results)
