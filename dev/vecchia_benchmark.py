"""VecchiaGP on the problems of sle_landmark_benchmark.py: seconds of training and prediction, and the error.

python dev/vecchia_benchmark.py PROBLEM N [NU] [SEED]      PROBLEM: 1d, 2d, 3d, 6d, 10d, rough4, ...
Known noise; error = RMSE at 1000 new points / standard deviation of the function.
"""
import sys
import time

import numpy as np
from sle_landmark_benchmark import NOISE, PROBLEMS

from fvgp import VecchiaGP


def rough4(n, m, rng):
    """400 waves in 4 dimensions with heavy-tailed frequencies: about as rough as a Matern process with nu = 1/2."""
    w = np.random.default_rng(7)
    u = w.standard_normal((400, 4))
    k = w.standard_t(1, size=(400, 1)) * 3 * u / np.linalg.norm(u, axis=1)[:, None]
    phase = w.uniform(0, 2 * np.pi, 400)
    return rng.uniform(size=(n, 4)), rng.uniform(size=(m, 4)), lambda x: np.cos(x @ k.T + phase).sum(1) / np.sqrt(200)


def main(name, n, nu=1.5, seed=0):
    rng = np.random.default_rng(seed)
    x, new, f = dict(PROBLEMS, rough4=rough4)[name](n, 1000, rng)
    truth = f(new)
    variance = (NOISE * truth.std()) ** 2
    y = f(x) + np.sqrt(variance) * rng.standard_normal(n)
    clock = [time.perf_counter()]
    gp = VecchiaGP(x, y, noise_variances=np.full(n, variance), nu=nu)
    gp.train()
    clock.append(time.perf_counter())
    means = [gp.posterior_mean(new)["m(x)"]]
    v = gp.posterior_covariance(new, variance_only=True)["v(x)"]
    clock.append(time.perf_counter())
    means.append(gp.posterior_mean(new, exact=True)["m(x)"])
    clock.append(time.perf_counter())
    near, exact = (np.sqrt(np.mean((m - truth) ** 2)) / truth.std() for m in means)
    covered = np.mean(np.abs(means[0] - truth) < 1.96 * np.sqrt(v))
    print(f"{name:7s} n={n} nu={nu} log L {gp.log_likelihood():.1f}: train {clock[1] - clock[0]:.1f} s, "
          f"predict {clock[2] - clock[1]:.2f} s, error {near:.4f}, 95% interval holds {covered:.3f}; "
          f"exact mean {clock[3] - clock[2]:.1f} s, error {exact:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *map(float, sys.argv[3:4]), *map(int, sys.argv[4:5]))
