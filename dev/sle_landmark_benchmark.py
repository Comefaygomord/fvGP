"""How to choose the landmarks of fvgp.sle.SLEKernel: accuracy, calibration and sparsity of S.

    python dev/sle_landmark_benchmark.py [--seeds 3] [--n 500] [--problems 1d,2d,...] [--out results.json]
    python dev/sle_landmark_benchmark.py --table results.json

Every model is trained on the marginal likelihood (local, 2 starts) with the true noise variance
given, and judged on held-out points. `free` leaves the support radius unbounded above;
`capped` bounds it so that at most 10% of S is nonzero, the regime gp2Scale needs.
Everything runs on one machine with exact linear algebra; results are written as they arrive.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one process per model, one thread each
import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path

from fvgp import GP
from fvgp import sle
from fvgp.kernels import wendland_anisotropic_gp2Scale_cpu

NOISE = 0.05            # noise standard deviation, relative to that of the function
CAP = 0.10              # largest fraction of nonzeros in S for `capped`


# ---- Problems: (x_train, x_test, f_train, f_test, distance or None) --------------------
def chirp_1d(n, m, rng):
    """1-D: a chirp with a jump, length scale changing by a factor of ten; points thin out to the right."""
    def f(x): return np.sin(2 * np.pi * 8 * (1 - x[:, 0]) ** 2) + 1.5 * (x[:, 0] > 0.6)
    return rng.beta(1, 2, (n, 1)), rng.uniform(0, .95, (m, 1)), f


def clusters_2d(n, m, rng):
    """2-D: 80% of the points in three tight clusters, the rest uniform; ripples of varying frequency."""
    def f(x): return np.sin(12 * x[:, 0] * x[:, 1]) + np.exp(-30 * ((x - [.7, .3]) ** 2).sum(1)) * 3 + x[:, 1]

    def draw(k):
        centers = np.array([[.2, .2], [.7, .3], [.5, .8]])
        c = centers[rng.integers(3, size=k)] + .06 * rng.standard_normal((k, 2))
        return np.clip(np.where(rng.uniform(size=(k, 1)) < .8, c, rng.uniform(size=(k, 2))), 0, 1)
    return draw(n), rng.uniform(size=(m, 2)), f


def ishigami_3d(n, m, rng):
    """3-D: the Ishigami function, strongly nonlinear with an interaction."""
    def f(x):
        z = np.pi * (2 * x - 1)
        return np.sin(z[:, 0]) + 7 * np.sin(z[:, 1]) ** 2 + .1 * z[:, 2] ** 4 * np.sin(z[:, 0])
    return rng.uniform(size=(n, 3)), rng.uniform(size=(m, 3)), f


def hartmann_6d(n, m, rng):
    """6-D: Hartmann, a few narrow wells."""
    A = np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14],
                  [3, 3.5, 1.7, 10, 17, 8], [17, 8, .05, 10, .1, 14]])
    P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])

    def f(x): return -np.exp(-(A * (x[:, None] - P) ** 2).sum(2)) @ np.array([1, 1.2, 3, 3.2])
    return rng.uniform(size=(n, 6)), rng.uniform(size=(m, 6)), f


def friedman_10d(n, m, rng):
    """10-D: Friedman, five of the ten inputs do nothing."""
    def f(x):
        return 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - .5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]
    return rng.uniform(size=(n, 10)), rng.uniform(size=(m, 10)), f


def graph(n, m, rng):
    """Not Euclidean: shortest paths on a random geometric graph with three walls.

    The points are node indices. The function oscillates along the path from a corner, so points on
    the two sides of a wall are close in the plane but have unrelated values.
    """
    p = rng.uniform(size=(2 * (n + m), 2))
    i, j = sp.triu(sp.csr_matrix(np.linalg.norm(p[:, None] - p[None], axis=2) < 0.05), 1).nonzero()
    keep = np.ones(len(i), bool)
    for wall, low in ((.25, True), (.5, False), (.75, True)):
        a, b = p[i], p[j]
        crossing = (a[:, 0] - wall) * (b[:, 0] - wall) < 0
        height = np.where(crossing, (a[:, 1] + b[:, 1]) / 2, np.nan)
        keep &= ~(crossing & ((height < .85) if low else (height > .15)))
    i, j = i[keep], j[keep]
    adjacency = sp.csr_matrix((np.linalg.norm(p[i] - p[j], axis=1), (i, j)), shape=(len(p),) * 2)
    label = connected_components(adjacency, directed=False)[1]
    nodes = np.flatnonzero(label == np.bincount(label).argmax())
    D = shortest_path(adjacency[nodes][:, nodes], directed=False)
    corner = np.argmin(p[nodes].sum(1))
    pick = rng.permutation(len(nodes))[:n + m].astype(float)[:, None]
    def f(x): return np.sin(9 * D[corner, x[:, 0].astype(int)])
    f.distance, f.positions = GraphDistance(D), p[nodes]
    return pick[:n], pick[n:], f


class GraphDistance:
    def __init__(self, D): self.D = D
    def __call__(self, a, b): return self.D[np.ix_(a[:, 0].astype(int), b[:, 0].astype(int))]


PROBLEMS = {"1d": chirp_1d, "2d": clusters_2d, "3d": ishigami_3d, "6d": hartmann_6d, "10d": friedman_10d,
            "graph": graph}


# ---- Models -----------------------------------------------------------------------------
MODELS = ["matern", "wendland", "all", "farthest/2", "farthest", "farthest/8", "cover", "kmeans", "random"]


def landmarks(rule, x, distance, seed):
    """n / 4 landmarks, or n / 2 and n / 8 for the farthest-point rule with that suffix."""
    rule, _, divisor = rule.partition("/")
    m = len(x) // int(divisor or 4)
    if rule == "farthest": return sle.farthest_point_landmarks(x, m, distance, seed)
    if rule == "random": return sle.random_landmarks(x, m, seed)
    if rule == "kmeans": return sle.kmeans_landmarks(x, m, seed)
    return rule


def cover_spacing(x, distance):
    """The covering radius of n / 4 farthest-point landmarks, for a like-for-like comparison."""
    z = sle.farthest_point_landmarks(x, len(x) // 4, distance)
    return float(np.max(sle.nearest_landmark_distance(x, z, distance)))


def density(kernel, x, radius, dim):
    if kernel is wendland_anisotropic_gp2Scale_cpu:
        return np.mean(kernel(x, x, np.r_[1., np.full(dim, radius)]) > 0.)
    h = np.r_[1., 1., 1., np.full(kernel.n_hyperparameters(dim) - 3, radius)]
    return kernel(x, x, h).nnz / len(x) ** 2


def cap_radius(kernel, x, dim, low, high):
    for _ in range(25):
        middle = np.sqrt(low * high)
        if density(kernel, x, middle, dim) > CAP: high = middle
        else: low = middle
    return low


def run(problem, model, regime, seed, n, m=500):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    x, xt, f = PROBLEMS[problem](n, m, rng)
    distance = getattr(f, "distance", None)
    scale = np.std(f(xt))
    noise = (NOISE * scale) ** 2
    y = f(x) + np.sqrt(noise) * rng.standard_normal(n)
    truth, dim, variance = f(xt), x.shape[1], np.var(y)
    if model in ("matern", "wendland"):
        if distance is not None: x, xt, dim = f.positions[x[:, 0].astype(int)], f.positions[xt[:, 0].astype(int)], 2
        kernel = wendland_anisotropic_gp2Scale_cpu if model == "wendland" else None
        bounds = np.array([[1e-2 * variance, 1e2 * variance]] + [[1e-2, 1e1]] * dim)
        if regime == "capped":
            bounds[1:, 1] = cap_radius(kernel, x, dim, 1e-3, 1e1)
            bounds[1:, 0] = 1e-2 * bounds[1:, 1]
    else:
        spacing = cover_spacing(x, distance) if model == "cover" else None
        kernel = sle.SLEKernel(landmarks(model, x, distance, seed), spacing, distance=distance,
                               ard=distance is None and dim > 1).for_data(x)
        bounds = kernel.hyperparameter_bounds(x, y)
        if regime == "capped":
            cap = cap_radius(kernel, x, dim, 1e-3 * bounds[3, 0], bounds[3, 1])
            bounds[3:] = [min(bounds[3, 0], 0.5 * cap), cap]
    h0 = np.exp(np.log(bounds).mean(axis=1))
    h0[0] = variance
    start = time.perf_counter()
    gp = GP(x, y, init_hyperparameters=h0, noise_variances=np.full(n, noise), kernel_function=kernel,
            prior_mean_function=lambda a, h: np.full(len(a), np.mean(y)))
    gp.train(hyperparameter_bounds=bounds, method="local", n_restarts=2, max_iter=40)
    seconds = time.perf_counter() - start
    mean = gp.posterior_mean(xt)["m(x)"]
    var = gp.posterior_covariance(xt, variance_only=True)["v(x)"] + noise
    observed = truth + np.sqrt(noise) * rng.standard_normal(m)
    z = (observed - mean) / np.sqrt(var)
    result = dict(problem=problem, model=model, regime=regime, seed=seed, n=n, seconds=seconds,
                  nrmse=float(np.sqrt(np.mean((mean - truth) ** 2)) / scale),
                  nlpd=float(np.mean(0.5 * z ** 2 + 0.5 * np.log(2 * np.pi * var / scale ** 2))),
                  coverage=float(np.mean(np.abs(z) < 1.96)), logml=float(gp.log_likelihood()),
                  density=float(sp.csr_matrix(gp.K).nnz / n ** 2), hyperparameters=gp.hyperparameters.tolist())
    if model not in ("matern", "wendland"):
        q = gp.prior.kernel._embed(xt, gp.hyperparameters)[1]
        result.update(landmarks=len(gp.prior.kernel.landmarks), columns=gp.kv.split_factor.U.shape[1],
                      uncovered=float(np.mean(q == 0.)))
    return result


def table(results):
    models = MODELS
    for regime in ("free", "capped"):
        for key, name in (("nrmse", "error / std"), ("nlpd", "NLPD"), ("coverage", "95% coverage"),
                          ("density", "nonzeros of S"), ("uncovered", "test points outside supports"),
                          ("landmarks", "landmarks"), ("seconds", "training s")):
            print(f"\n{regime}: {name} (median over seeds)\n{'':8s}" + "".join(f"{x:>11s}" for x in models))
            for problem in PROBLEMS:
                row = ""
                for model in models:
                    wanted = "free" if model == "matern" else regime
                    values = [r[key] for r in results if key in r and
                              (r["problem"], r["model"], r["regime"]) == (problem, model, wanted)]
                    row += f"{np.median(values):11.3g}" if values else f"{'-':>11s}"
                print(f"{problem:8s}{row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--problems", default=",".join(PROBLEMS))
    parser.add_argument("--out", default="sle_landmark_results.json")
    parser.add_argument("--table")
    options = parser.parse_args()
    if options.table:
        table(json.load(open(options.table)))
        raise SystemExit
    jobs = []
    for seed in range(options.seeds):
        for problem in options.problems.split(","):
            for model in MODELS:
                if (problem, model) == ("graph", "kmeans"): continue    # needs coordinates
                if model in ("matern", "wendland", "all", "farthest", "random"):
                    jobs.append((problem, model, "free", seed, options.n))
                if model != "matern": jobs.append((problem, model, "capped", seed, options.n))
    results = []
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        futures = {pool.submit(run, *job): job for job in jobs}
        for future in as_completed(futures):
            try: results.append(future.result())
            except Exception as e: print("FAILED", futures[future], type(e).__name__, str(e)[:200], flush=True)
            json.dump(results, open(options.out, "w"))
    table(results)
