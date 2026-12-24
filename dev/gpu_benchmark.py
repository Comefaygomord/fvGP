"""CPU against GPU for the dense steps of a GP: seconds, and the difference of the results.

    python dev/gpu_benchmark.py [N ...] [--engine torch|cupy] [--device cuda:0]

``--device cpu`` runs the GPU code path on the CPU with PyTorch, to check the script itself.
"""
import argparse
import time
import warnings

import numpy as np

from fvgp import GP


def seconds(f, repeat=3):
    f()   # the first call sets the device up
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = f()   # every result is a host array or a float, so the device has finished
        times.append(time.perf_counter() - start)
    return min(times), np.asarray(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", type=int, nargs="*", default=[1000, 4000, 8000, 12000])
    parser.add_argument("--engine", default="torch")
    parser.add_argument("--device", default="cuda:0")
    options = parser.parse_args()
    warnings.simplefilter("ignore", FutureWarning)
    print(f"{'n':>6} {'step':<22} {'CPU s':>8} {'GPU s':>8} {'ratio':>6}  largest relative difference")
    for n in options.sizes:
        rng = np.random.default_rng(0)
        x, x_pred, x_new = rng.random((n, 2)), rng.random((1000, 2)), rng.random((50, 2))
        y, hps = np.sin(6 * x[:, 0]) + np.cos(5 * x[:, 1]), np.array([1.0, 0.3, 0.4])

        def own_kernel(x1, x2, h):   # any kernel but the default: K comes from the host
            d2 = (np.subtract.outer(x1[:, 0], x2[:, 0]) / h[1]) ** 2 + (np.subtract.outer(x1[:, 1], x2[:, 1]) / h[2]) ** 2
            return h[0] * np.exp(-np.sqrt(d2))
        args = {"GPU_engine": options.engine, "GPU_device": options.device}
        rows = {}
        for device in ("cpu", "gpu"):
            gp = GP(x, y, hps, np.full(n, 0.01), compute_device=device, args=dict(args))
            own = GP(x, y, hps, np.full(n, 0.01), compute_device=device, args=dict(args), kernel_function=own_kernel)
            rows[device] = [
                ("likelihood", seconds(lambda: gp.log_likelihood(hps * 1.01))),
                ("gradient", seconds(lambda: gp.neg_log_likelihood_gradient(hps * 1.01))),
                ("likelihood, own kernel", seconds(lambda: own.log_likelihood(hps * 1.01))),
                ("variance, 1000 points", seconds(lambda: gp.posterior_covariance(x_pred, variance_only=True)["v(x)"]))]
            start = time.perf_counter()
            gp.update_gp_data(x_new, np.zeros(50), noise_variances_new=np.full(50, 0.01))
            rows[device].append(("append 50 points", (time.perf_counter() - start, np.asarray(gp.log_likelihood()))))
            del gp, own
        for (step, (cpu, a)), (_, (gpu, b)) in zip(rows["cpu"], rows["gpu"]):
            print(f"{n:6d} {step:<22} {cpu:8.3f} {gpu:8.3f} {cpu / gpu:6.1f}  {np.max(np.abs(a - b) / np.abs(a)):.1e}", flush=True)


if __name__ == "__main__":
    main()
