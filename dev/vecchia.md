# VecchiaGP: what it is, what was measured

`fvgp/vecchia_gp.py`. The idea and the formulas are in the module docstring. Papers:

- Katzfuss, Guinness, Lawrence, *Scaled Vecchia approximation for fast computer-model emulation*,
  https://arxiv.org/abs/2005.00386: neighbors in units of the length scales, points in random order.
- Datta, Banerjee, Finley, Gelfand, *Hierarchical nearest-neighbor Gaussian process models*,
  https://arxiv.org/abs/1406.7343: why the approximation is a Gaussian process itself.
- Schaefer, Katzfuss, Owhadi, *Sparse Cholesky factorization by Kullback-Leibler minimization*,
  https://arxiv.org/abs/2004.14455: the same factors as the best sparse approximation of the inverse, hence the
  preconditioner of the exact mean.

No code was taken from another library. GPBoost (Apache 2.0) served for comparison only.

## Against the other models

4 CPU cores, 15 GB, one run each, 1000 predictions. Error = RMSE / standard deviation of the function. "3d", "6d",
"10d" and "1d" are the problems of `dev/sle_landmark_benchmark.py`, "rough4" has 400 waves in 4-D. The noise is known,
except for GPBoost, which learns it. Dense GP: Matern 3/2, five starts in 3-D and for rough4, one start in 6-D and 10-D.

| Problem | n | VecchiaGP | GPBoost, Vecchia | Dense GP | SLE |
|---|---|---|---|---|---|
| 3d | 5 000 | 6.6 s, 0.030 | 3.1 s, 0.035 | 65 s, 0.030 | 192 s, 0.178 |
| rough4 | 5 000 | 2.6 s, 0.415 | 2.7 s, 0.412 | 36 s, 0.414 | |
| 6d | 5 000 | 4.8 s, 0.114 | 5.4 s, 0.146 | 28 s, 0.099 | more than 300 s |
| 10d | 5 000 | 3.9 s, 0.020 | 8.8 s, 0.022 | 86 s, 0.020 | |
| 1d | 20 000 | 2.9 s, 0.016 | 3.8 s, 0.016 | | 108 s, 0.037 |
| 3d | 20 000 | 5.4 s, 0.019 | 12.9 s, 0.024 | | more than 300 s |
| rough4 | 20 000 | 4.2 s, 0.357 | 8.9 s, 0.342 | | |
| 6d | 20 000 | 6.6 s, 0.064 | 28.5 s, 0.098 | | |
| 10d | 20 000 | 6.5 s, 0.017 | 66.4 s, 0.017 | | |
| 3d | 100 000 | 14.8 s, 0.012 | | | |
| 6d | 100 000 | 18.5 s, 0.038 | | | |

The runs with 100 000 points used 0.5 GB of memory.
GPBoost predicts faster: 1000 points in 0.02 s, against 0.3 to 0.4 s here, and it does better on rough4 at 20 000 points.

## The smoother kernel and the exact mean

`python dev/vecchia_benchmark.py 6d 20000 2.5`. Error of the default mean, then of `exact=True` with its extra seconds.

| Problem | n | nu = 3/2 | exact | nu = 5/2 | exact |
|---|---|---|---|---|---|
| 3d | 5 000 | 0.0301 | 0.0303 (0.5 s) | 0.0228 | 0.0235 (0.6 s) |
| rough4 | 5 000 | 0.415 | 0.414 (0.5 s) | 0.426 | 0.424 (0.6 s) |
| 6d | 5 000 | 0.114 | 0.099 (0.8 s) | 0.106 | 0.092 (0.9 s) |
| 10d | 5 000 | 0.0204 | 0.0184 (1.0 s) | 0.0182 | 0.0141 (1.2 s) |
| 3d | 20 000 | 0.0186 | 0.0199 (19 s) | 0.0144 | 0.0146 (28 s) |
| 6d | 20 000 | 0.0643 | 0.0536 (17 s) | 0.0614 | 0.0498 (11 s) |
| 10d | 20 000 | 0.0171 | 0.0137 (15 s) | 0.0149 | 0.0094 (24 s) |

- The likelihood picked the better nu in every row: 3/2 on rough4, 5/2 elsewhere.
- The exact mean helps in 6 and 10 dimensions, where 200 neighbors are not enough, and not in 3 and 4.
- K is stored in double precision up to 16 000 points, then in single precision where the noise allows it, else computed
  anew for each product. With a noise of 2.5e-6 s^2 (3d) single precision diverged.

## Design decisions

- **numpy and threads, no compiled code.** Batched `np.linalg.solve` on small matrices was as fast as a C prototype
  (n = 10 000, 30 neighbors: 0.06 s for the likelihood, 0.09 s with the gradient) and needs no compiler on Windows.
- **Training from coarse to fine**: three starts on 1000 points, then the best one on four times as many each time. The
  noise starts each level at no less than 1% of the variance: from almost zero noise training could not come back.
  In 6 and more dimensions the neighbors are only nearly the nearest while training.
- **Points that share their neighbors share a factorization**, and mean and variance at the same points are computed once.
  `ask()` in gpCAM, at 5000 points in 6-D: expected improvement 0.8 s, noisy expected improvement 2.8 s.
- **S is scaled to the variances from the data alone.** Without that, a cluster of predictions took each other for
  neighbors, lost the data, and got variances up to 10 times the prior's.
- **Not adopted: VIF** (Vecchia plus inducing points, https://arxiv.org/abs/2507.05064). A prototype gained less than
  the exact mean and the smoother kernel, for more code and more hyperparameter-dependent parts.
- **`GP` never switches to a VecchiaGP**; `choose_gp` does, above 5000 points (dev/model_choice.md).

## Limits

One output, a Matern kernel, a constant prior mean, Euclidean inputs, no GPU. The approximation is worst for smooth
functions with very little noise and in 6 and more dimensions, where neighbors are far; there use more `neighbors`,
`nu=2.5` and the exact mean. `exact=True` corrects the mean only, not the variances.

## SLE training in 3-D

With `n_restarts=1`, `GP.train` with the SLE kernel still stops early on a 3-D problem with 5000 points: -log L = 1522.7,
a length scale at its upper bound, against 1046.3. The default (five starts on a quarter of the data) reaches 1046.3.
