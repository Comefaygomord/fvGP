# Dense GPs on the GPU in mixed precision

`fvgp/gp_mixed.py`, used by `linalg_mode="Chol"` with `compute_device="gpu"` from 500 points on.
`args={"GPU_precision": "double"}` turns it off.

## Why

A Cholesky factorization in float32 was about 12 times faster than in float64 on a Tesla T4 (consumer cards also
have few float64 units). GPyTorch uses float32 by default, so fvGP was behind it there. But float32 alone is not
accurate: rounding errors are relative to the largest entries of A = K + V (the signal variance), while the solution
depends on the smallest eigenvalues (the noise). With signal variance / noise near 1e6 the factorization fails.

## How

1. **Pivots in float64.** A pivoted Cholesky picks up to 128 rows that explain most of K. Their part of the factor,
   L_p and U = A_rp L_p^-T, is in float64 and costs O(128 n^2). What remains, S = A_rr - U U^T, is hundreds of times
   smaller for smooth kernels, and so are its rounding errors.
2. **The rest in float32.** S = L L^T, recursive, in place, nearly all of it matrix products.
3. **Correction in float64, only O(n^2) products.** Solves by iterative refinement: r = b - A x, x += (L L^T)^-1 r.
   The log-determinant: with F = L^-1 S L^-T - I (the rounding error, small),
   log|S| = log|L L^T| + tr(F) - |F|^2 / 2 + ..., where tr(F) is estimated as the mean of z^T F z over 8 fixed vectors
   of random signs; the second-order term is computed only if the error is above 1e-2.
4. **float64 as the fallback**, if S is not positive definite in float32 or the error stays above 0.1.

The gradient needs one inverse (float32) and, with the default kernel, one n x n matrix for all dimensions together.
Storage on the card is one float32 matrix. With the default kernel K is not formed on the host.

## Accuracy

Against float64 on a CPU (n = 1500 and 4000, D = 3 and 8, extreme hyperparameters included): log-determinant within
1e-6 to 2e-3, solves within 1e-7. Predicted variances are not
refined: relative errors of 1e-6 to 5e-6, and 3e-4 where the noise is 1e-6 of the signal variance. Training reaches the same optimum (see below for an extreme case).

## Speed

Kaggle, one Tesla T4 (15 GB), one job per card with two cards at work at once, Matern-3/2 with one length scale per
dimension, learned noise, 2000 test points. GPyTorch: exact GP, float32, Cholesky (forced; its default for more than
800 points is conjugate gradients).
The tables other than the one on full training were made before the training change of PR 21.

One likelihood with its gradient, 3-D, seconds:

| n | fvGP, float64 | fvGP, mixed | GPyTorch float32 |
|---|---|---|---|
| 1000 | | 0.021 | **0.012** |
| 2000 | | 0.047 | **0.037** |
| 5000 | | **0.16** | 0.21 |
| 10000 | 6.2 | **0.70** | 1.4 |
| 15000 | | **2.0** | 4.9 |
| 20000 | | **3.6 to 4.2** | out of memory |
| 30000 | | **11.5** | not run |

Full training, seconds. fvGP: its default, 5 starts (from 1000 points on, on a quarter of the data), and one start;
GPyTorch: one start, L-BFGS-B (BoTorch's `fit_gpytorch_mll_scipy`). RMSE against the true function:

| n | D | fvGP, 5 starts | fvGP, 1 start | GPyTorch | fvGP RMSE | GPyTorch RMSE |
|---|---|---|---|---|---|---|
| 1000 | 3 | 0.96 | **0.70** | 0.72 | 0.0275 | 0.0277 |
| 1000 | 8 | 1.5 | 1.0 | **0.51** | 0.0308 | 0.0304 |
| 2000 | 3 | 3.3 | **1.2** | 1.6 | 0.0212 | 0.0215 |
| 2000 | 8 | 5.0 | 2.3 | **0.9** | 0.0229 | 0.0230 |
| 5000 | 3 | **2.7** | 7.3 | 9.8 | 0.0163 | 0.0169 |
| 5000 | 8 | **4.4** | 12.7 | 9.2 | 0.0164 | 0.0164 |
| 10000 | 3 | **9.4** | | 56 | 0.0117 | 0.0120 |
| 10000 | 8 | **16.6** | | 94 | 0.0134 | 0.0159 |
| 20000 | 3 | **44** | | out of memory | 0.0093 | |
| 20000 | 8 | **79** | | out of memory | 0.0099 | |

With 5 starts the log-likelihood fvGP reached was higher than GPyTorch's in every row, by 0.7 to 27.

The training stops once an iteration in logarithmic coordinates improves the likelihood by less than 10 times its
estimated rounding error (`GPMarginalLikelihood.evaluation_error`). Without this rule the line searches at the end
compared rounding errors: 95 evaluations instead of 43 in float64 (n = 1500, D = 3), 197 instead of 41 with a
signal-to-noise ratio of 1e8. With it: 41 and 63; the latter ends 0.5 below the optimum in log-likelihood.

Peak memory on the card at 10000 points: 0.92 GB against 4.8 GB. At 20000 points: 2.6 GB.
Predicting 2000 points, mean and variance, at 10000 data points: 0.10 s (GPyTorch 0.5 s).

## Beyond 20000 points

Training on 10000 random points and conditioning on all of them once with those hyperparameters, against GPyTorch's
sparse variational GP (SVGP, 512 inducing points):

| n | D | fvGP, s | SVGP, s | fvGP RMSE | SVGP RMSE |
|---|---|---|---|---|---|
| 20000 | 3 | **12.9** | 22.9 | **0.0098** | 0.0105 |
| 50000 | 3 | 35.2 | **23.5** | 0.0067 | 0.0068 |
| 50000 | 8 | 30.8 | **22.8** | **0.0089** | 0.0124 |

This needs 12.6 GB on the card at 50000 points. It is a recipe, not a default:

```python
noise = dict(noise_function=lambda x, h: np.full(len(x), h[-1]))
kw = dict(compute_device="gpu", kernel_function="matern", init_hyperparameters=start, **noise)
h = GP(x[subset], y[subset], **kw).train(hyperparameter_bounds=bounds)
gp = GP(x, y, **{**kw, "init_hyperparameters": h})
```

## Limits

- One seed per case, smooth synthetic functions, one type of card (T4). On a card with fast float64 the gain is
  smaller; not measured.
- Below about 3000 points one evaluation is faster in GPyTorch, and in 8-D so is its training.
- **A user kernel is computed on the CPU**: 13 s per evaluation at 10000 points, nearly all of it outside the
  factorization. Its signal-variance gradient is also less accurate at extreme signal-to-noise ratios.
- The same code runs with cupy, but only torch was run on a card. Apple GPUs have no float64 and are not supported
  by this path.
