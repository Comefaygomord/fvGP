"""One likelihood evaluation with K on the client ("sparseMINRES", "sparseLU") and on the workers
("distributedCG"): time and peak memory of the client process, on a LocalCluster.

    python dev/distributed_cg_benchmark.py N MODE WORKERS [neighbors=140] [address of a scheduler]

One line of JSON per run. A LocalCluster shares one machine's memory bandwidth and has no network, so
this shows that the mode works and what the client saves, not what a real cluster gains: for that,
pass the scheduler's address.
"""
import json
import resource
import sys
import time
import warnings

import numpy as np
from dask.distributed import Client, LocalCluster

from fvgp import GP


def main(n, mode, workers, neighbors, address=None):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    x = rng.random((n, 2))
    y = np.sin(6 * x[:, 0]) * np.cos(5 * x[:, 1]) + 0.05 * rng.normal(size=n)
    radius = np.sqrt(neighbors / (np.pi * n))
    hps = np.array([1.0, radius, radius])
    cluster = None if address else LocalCluster(n_workers=workers, threads_per_worker=1, dashboard_address=None)
    with Client(address or cluster) as client:
        client.wait_for_workers(workers)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # MB; ru_maxrss is in KB on Linux
        start = time.time()
        gp = GP(x, y, hps, noise_variances=np.full(n, 0.01), gp2Scale=True, dask_client=client,
                linalg_mode=mode, gp2Scale_batch_size=5000)
        built = time.time() - start
        start = time.time()
        likelihood = gp.log_likelihood(hps * 1.1)
        seconds = time.time() - start
        variance = gp.marginal_likelihood.log_likelihood_variance()
        print(json.dumps(dict(
            n=n, mode=mode, workers=workers, nnz_per_row=round(gp.K.nnz / n), build_s=round(built, 2),
            likelihood_s=round(seconds, 2), likelihood=float(likelihood),
            likelihood_sd=None if variance is None else round(variance ** 0.5, 2),
            client_peak_MB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            client_before_MB=round(before))), flush=True)
        del gp
    if cluster: cluster.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), a[1], int(a[2]), int(a[3]) if len(a) > 3 else 140, a[4] if len(a) > 4 else None)
