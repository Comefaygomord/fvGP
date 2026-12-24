"""Train and predict with fvgp.grid_gp.GridGP on n points of an exact Matern (nu = 1) field.

    python dev/million_points_2d.py [n] [nodes per axis] [noise variance]

The field is drawn without approximation by circulant embedding on a 2048 x 2048 lattice; the data and the
test points are random nodes of that lattice, which is not aligned with the grid of GridGP.
"""
import platform
import sys
import time

import numpy as np
from scipy.fft import fft2
from scipy.special import k1

from fvgp.grid_gp import GridGP

TRUE = [1.0, 0.08, 0.15]


def draw(n, noise, rng, m=2048):
    """n noisy observations and 20000 other points with their true values."""
    d = np.minimum(np.arange(2 * m), 2 * m - np.arange(2 * m)) / m
    r = np.sqrt(2 * ((d[:, None] / TRUE[1]) ** 2 + (d[None, :] / TRUE[2]) ** 2))
    r[0, 0] = 1e-10
    spectrum = fft2(TRUE[0] * r * k1(r), workers=-1).real
    assert spectrum.min() > -1e-6 * spectrum.max()
    white = rng.standard_normal((2 * m, 2 * m)) + 1j * rng.standard_normal((2 * m, 2 * m))
    field = fft2(np.sqrt(np.maximum(spectrum, 0)) * white, workers=-1).real[:m, :m] / (2 * m)
    nodes = rng.choice(m * m, n + 20000, replace=False)
    x, f = np.stack([nodes // m, nodes % m], axis=1) / m, field.ravel()[nodes]
    return x[:n], f[:n] + np.sqrt(noise) * rng.standard_normal(n), x[n:], f[n:]


if __name__ == "__main__":
    n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 1000000
    nodes = int(sys.argv[2]) if len(sys.argv) > 2 else 510
    noise = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    x, y, x_test, f_test = draw(n, noise, np.random.default_rng(1))
    print(f"{platform.platform()}, numpy {np.__version__}")
    print(f"n = {n}, nodes = {nodes}, truth {TRUE + [noise]}", flush=True)
    start = time.perf_counter()
    gp = GridGP(x, y, nodes=nodes)
    gp.train()
    print(f"training               {time.perf_counter() - start:7.1f} s   {gp.hyperparameters.round(4)}", flush=True)
    t = time.perf_counter()
    m, v = gp.posterior_mean(x_test)["m(x)"], gp.posterior_covariance(x_test, variance_only=True)["v(x)"]
    print(f"first prediction       {time.perf_counter() - t:7.1f} s   20000 points, mean and variance")
    t = time.perf_counter()
    gp.posterior_mean(x), gp.posterior_covariance(x, variance_only=True)
    print(f"predictions at x_data  {time.perf_counter() - t:7.1f} s   {n} points")
    print(f"error (RMSE) {np.sqrt(np.mean((m - f_test) ** 2)):.4f}, predicted {np.sqrt(np.mean(v)):.4f}; 95% intervals "
          f"hold {np.mean(np.abs(m - f_test) < 1.96 * np.sqrt(v)):.1%}; grid error {gp.grid_error():.4f}")
    print(f"log-likelihood {gp.log_likelihood():.1f}")
    try:
        import resource
        print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    except ImportError:         # Windows
        pass
