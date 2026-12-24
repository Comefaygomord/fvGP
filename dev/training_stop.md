# Where local training stops

Date: 2026-12-24. `GP.train(method="local")` with the default bounds, before and after the change.

**Cause.** scipy's `tol` is, for L-BFGS-B, the *fraction* of the objective below which an iteration's gain ends the run.
With the default 1e-4 and a log-likelihood of 500 that is 0.05 per iteration, while a hyperparameter whose optimum is
far away in its own unit can move slowly and still have a lot to gain.

**Change.** The starts run as before. One more run continues from the best of them, on the logarithm of the
hyperparameters whose bounds are positive and span a decade. There the gradient is the change of the log-likelihood per
relative change of a hyperparameter and needs no scaling, so it decides: the run ends when no entry exceeds
`100 * tolerance` (0.01). From 1000 points on, the last run on all the data uses the same criterion.

**Measured.** 10 problems (7 synthetic with noise 0.1, and the real sets `airfoil`, `concrete` and `powerplant`;
`benchmarks/problems.py`) in 1 to 10 dimensions, seeds 10 to 13 (10 and 11 at 1000 points, without `concrete`),
one thread per training. Outputs with variance 1, and the same outputs times 10 with the same default starting point.
RMSE against the noise-free function, or held-out data for the real sets; ratios are geometric means,
p is Wilcoxon's signed-rank test on the RMSE. The runs before and after followed each other on the same machine, so the
times, some of them of 0.05 s, are rough.

| starts | outputs | points | pairs | likelihood more than 0.5 higher | lower | largest gain | RMSE after / before (range) | p | CRPS | time |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | variance 1 | 50 | 40 | 11 | 0 | 10 | 0.999 (0.95 to 1.06) | 0.7 | 1.000 | 1.03 |
| 1 | variance 1 | 200 | 40 | 21 | 0 | 34 | 0.978 (0.74 to 1.19) | 0.1 | 0.996 | 1.43 |
| 1 | variance 1 | 1000 | 18 | 11 | 0 | 145 | 0.928 (0.57 to 1.03) | 0.6 | 0.989 | 1.42 |
| 1 | 10x | 50 | 40 | 27 | 0 | 49 | 0.908 (0.48 to 1.13) | 0.05 | 0.897 | 1.31 |
| 1 | 10x | 200 | 40 | 35 | 0 | 216 | 0.792 (0.24 to 1.14) | 6e-07 | 0.798 | 1.96 |
| 1 | 10x | 1000 | 18 | 17 | 0 | 365 | 0.926 (0.59 to 1.12) | 0.03 | 0.913 | 1.47 |
| 5 | variance 1 | 50 | 40 | 2 | 0 | 1 | 0.998 (0.94 to 1.03) | 0.4 | 0.999 | 0.79 |
| 5 | variance 1 | 200 | 40 | 15 | 0 | 27 | 0.985 (0.77 to 1.05) | 0.04 | 0.995 | 1.06 |
| 5 | variance 1 | 1000 | 18 | 0 | 0 | 0 | 1.000 (1.00 to 1.00) | 1 | 1.000 | 0.96 |
| 5 | 10x | 50 | 40 | 17 | 0 | 17 | 0.985 (0.51 to 1.12) | 0.9 | 0.981 | 0.87 |
| 5 | 10x | 200 | 40 | 24 | 0 | 108 | 0.955 (0.58 to 1.13) | 0.1 | 0.957 | 1.10 |
| 5 | 10x | 1000 | 18 | 0 | 1 | 0 | 1.000 (1.00 to 1.00) | 0.2 | 1.000 | 0.96 |

- With the default 5 starts little changes for outputs of variance 1: the restarts already made up for most early stops.
- The likelihood improves far more reliably than the error: single errors get up to 19% worse with a better likelihood.
- The one loss is 0.6 in the log-likelihood, out of 2435, with the same error to 0.5%.

**Rejected: all starts in logarithmic coordinates.** Faster, and as good on most problems, but the first long step
from the default start (all ones) can end in the optimum where everything is noise. Outputs times 10, one start: test
error up to 30 times larger at 1000 points, 1.3 times on average at 50 and 150 points (30 pairs each).

**Rejected: `tolerance` 1e-9 without logarithmic coordinates.** Reaches the optimum too, in about 3 times the
time.

Not measured: more than 1000 points, custom kernels, non-Euclidean inputs, Kronecker mode, asynchronous training
(it runs the same code).
