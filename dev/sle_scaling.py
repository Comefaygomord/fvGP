"""Cost of fvgp.sle.SLEKernel under gp2Scale: assembly of S, sparse LU, one tell().

    python dev/sle_scaling.py DIM N [NONZEROS_PER_ROW [LANDMARKS ...]]

The radius is set so that S has about the given number of nonzeros per row (default 50).
LANDMARKS are any of all, n/2, n/4 (the default) and all+knn. Each step is reported on stderr as it ends.
"""
import sys
import time
import warnings

import numpy as np
from distributed import Client, LocalCluster

from fvgp import GP, sle


def timed(step, f):
    start = time.perf_counter()
    result = f()
    seconds = time.perf_counter() - start
    print(f"  {step}: {seconds:.1f} s", file=sys.stderr, flush=True)
    return result, seconds


def main(dim, n, per_row=50.0, names=("all", "n/2", "n/4")):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(n + 100, dim))
    y = np.sin(6 * x[:, 0]) + np.cos(5 * x[:, -1])
    x_test = rng.uniform(size=(500, dim))
    probe = slice(0, 300)
    with LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as cluster, Client(cluster) as client:
        for name in names:
            z = "all" if name.startswith("all") else sle.random_landmarks(x[:n], n // int(name[-1]))
            kernel = sle.SLEKernel(z, neighbors=10 if name.endswith("+knn") else None)
            fitted, low, high = kernel.for_data(x[:n]), 1e-4, 30.0
            for _ in range(25):
                r = np.sqrt(low * high)
                h = np.array([1.0, 1.0, 1.0, r])
                if fitted(x[probe], x[:n], h).nnz / 300 > per_row: high = r
                else: low = r
            gp, build = timed("build", lambda: GP(x[:n], y[:n], h, np.full(n, 0.01), kernel_function=kernel, gp2Scale=True,
                                                  dask_client=client, gp2Scale_batch_size=max(500, n // 6),
                                                  gp2Scale_distribution="rowwise", linalg_mode="sparseLU"))
            _, assembly = timed("assemble S", lambda: gp.prior.compute_prior_covariance_matrix(gp.x_data, h))
            _, likelihood = timed("likelihood", lambda: gp.log_likelihood(h * 1.001))
            fill = (gp.kv.LU_factor.L.nnz + gp.kv.LU_factor.U.nnz) / gp.K.nnz
            _, variance = timed("variance", lambda: gp.posterior_covariance(x_test, variance_only=True))
            outside = np.mean(gp.prior.kernel._embed(x_test, h)[1] == 0.0)
            per = gp.K.nnz / n
            _, tell = timed("tell", lambda: gp.update_gp_data(x[n:], y[n:], noise_variances_new=np.full(100, 0.01)))
            print(f"{dim}-D n={n:6d} landmarks {name:4s} r={r:.3f} nnz/row {per:4.0f} "
                  f"p={gp.kv.split_factor.U.shape[1]:2d} "
                  f"outside supports {outside:4.0%} | S {assembly:5.1f} s, likelihood {likelihood:6.1f} s, LU fill "
                  f"{fill:5.1f}x, variance at 500 points {variance:5.1f} s, tell(100 points) {tell:6.1f} s", flush=True)
            del gp
            import gc
            gc.collect()
            client.run(lambda: None)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), *map(float, sys.argv[3:4]),
         **({"names": sys.argv[4:]} if len(sys.argv) > 4 else {}))
