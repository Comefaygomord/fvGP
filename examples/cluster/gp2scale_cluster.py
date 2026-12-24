"""A GP whose covariance matrix is too large for one machine, on a dask cluster.

With linalg_mode="distributedCG" every worker keeps a strip of rows of K, and the linear system and
the log-determinant are computed where the strips are. This script only ever holds vectors.

On a cluster with SLURM:       sbatch gp2scale_cluster.slurm
With any running scheduler:    python gp2scale_cluster.py --scheduler-file scheduler.json --workers 4
On this machine, as a trial:   python gp2scale_cluster.py --points 20000
"""
import argparse
import sys
import time

import numpy as np
from dask.distributed import Client
from loguru import logger

from fvgp import GP


def truth(x):
    return np.sin(6 * x[:, 0]) * np.cos(5 * x[:, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler-file", help="file written by `dask scheduler --scheduler-file`")
    parser.add_argument("--workers", type=int, default=1, help="workers to wait for before starting")
    parser.add_argument("--points", type=int, default=1_000_000)
    parser.add_argument("--train", type=int, default=0, help="MCMC steps; 0 keeps the initial hyperparameters")
    arguments = parser.parse_args()

    # Without a scheduler file: a cluster on this machine. If this script can reach the workers
    # directly, as on most clusters, direct_to_workers=True takes the scheduler out of the way.
    if arguments.scheduler_file: client = Client(scheduler_file=arguments.scheduler_file, direct_to_workers=True)
    else: client = Client(n_workers=2, threads_per_worker=2)
    client.wait_for_workers(arguments.workers)   # K is cut for the workers present when the GP is made
    print("threads per worker:", client.nthreads(), flush=True)

    # fvGP's own log, with the time of every solve
    logger.enable("fvgp")
    logger.remove()
    logger.add(sys.stdout, level="DEBUG", filter=lambda record: "distributedCG" in record["message"])

    rng = np.random.default_rng(0)
    x = rng.random((arguments.points, 2))
    y = truth(x) + 0.1 * rng.normal(size=len(x))

    # The default gp2Scale kernel, Wendland: [signal variance, one support radius per dimension].
    # The radius sets the number of nonzeros per row, here about 200, and with it the memory:
    # about 12 bytes x 200 x points for one K, over the whole cluster. Training holds two.
    radius = np.sqrt(200 / (np.pi * len(x)))
    hyperparameters = np.array([1.0, radius, radius])
    bounds = np.array([[0.01, 100.0], [radius / 3, 1.5 * radius], [radius / 3, 1.5 * radius]])

    start = time.time()
    gp = GP(x, y, hyperparameters, noise_variances=np.full(len(x), 0.01), gp2Scale=True, dask_client=client,
            gp2Scale_batch_size=10000, linalg_mode="distributedCG")
    print(f"GP created in {time.time() - start:.1f} s, log likelihood {gp.log_likelihood():.1f}", flush=True)

    if arguments.train:
        start = time.time()
        gp.train(hyperparameter_bounds=bounds, method="mcmc", max_iter=arguments.train)
        print(f"trained in {time.time() - start:.1f} s: {gp.hyperparameters}", flush=True)

    x_pred = rng.random((1000, 2))
    mean = gp.posterior_mean(x_pred)["m(x)"]
    print(f"error of the posterior mean (RMSE): {np.sqrt(np.mean((mean - truth(x_pred)) ** 2)):.4f}", flush=True)


if __name__ == "__main__":   # needed: dask starts its workers by importing this file
    main()
