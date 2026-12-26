# The kernel for tables of real data

`GP(x, y, kernel_function="tabular")`, `fvgp/tabular.py`. 4 CPU cores, December 2026.

On tables of real measurements boosted trees had smaller errors than the default Matern kernel. The question was whether a
Gaussian process can do as well without giving up what gpCAM needs from it: a covariance function, honest error bars,
cheap appends.

## What was measured

18 tables with numerical inputs, 3 to 33 columns, random training points, 2000 test points or a fifth of the table. Errors are relative to the
standard deviation of y. *Development* (8, used to choose the kernel): airfoil, concrete, wine, california, powerplant,
abalone, cpu_act, sulfur. *Held out* (10): diamonds, elevators, ailerons, miami, house_16h, pol, brazilian_houses,
house_sales, medical_charges, bike_sharing. Seven of the ten are in the benchmark of Grinsztajn et al. 2022, "Why do tree-based models
still outperform deep learning on typical tabular data?". One held-out table, ailerons, was also used once later, to reject
tied length scales.

Trees: LightGBM, CatBoost and scikit-learn's ExtraTrees and histogram boosting, with their default settings or close to them, not
tuned for each table. They give no error bars; the variance used for them is the mean squared error in 5-fold
cross-validation, the same everywhere. RMSE and CRPS are geometric means over the tables, the negative log density (nld) is a mean.

## Held-out tables, 1000 points, final code

Two draws that were not used before.

| | RMSE | CRPS | nld | coverage of 95 % |
|---|---|---|---|---|
| CatBoost | 0.308 | 0.153 | 0.514 | 95.3 % |
| Matern 3/2 (default) | 0.275 | 0.122 | 0.246 | 94.1 % |
| tabular | **0.269** | **0.116** | **-0.064** | 93.5 % |

CatBoost was better in 2 of the 20 pairs (house_16h and brazilian_houses, one draw each). Against the default kernel the
gain in RMSE is small on these tables, 2 %; most of it is in the density, that is in the error bars.

An earlier draw with the prototype of the same kernel, with the other trees:

| 1000 points | LightGBM | ExtraTrees | hist. boosting | CatBoost | Matern 3/2 | tabular |
|---|---|---|---|---|---|---|
| held out, 10 tables | 0.320 | 0.317 | 0.310 | 0.298 | 0.259 | **0.246** |
| development, 8 tables | 0.384 | 0.378 | 0.393 | 0.361 | 0.355 | **0.321** |

With 500 points: held out 0.376, 0.366, 0.362, 0.349, 0.320, **0.319**. The development rows favour the kernel, because
it was chosen on them.

## 5000 points, 13 tables, one draw, final code

| | RMSE | CRPS | nld | coverage of 95 % |
|---|---|---|---|---|
| LightGBM | 0.259 | 0.132 | 0.095 | 95.4 % |
| hist. boosting | 0.268 | 0.134 | 0.125 | 95.2 % |
| ExtraTrees | 0.274 | 0.138 | 0.135 | 94.9 % |
| CatBoost | 0.243 | 0.125 | 0.036 | 95.4 % |
| tabular | **0.212** | **0.088** | **-0.091** | 94.3 % |

CatBoost was better on ailerons (0.391 against 0.395). Training took 65 to 105 s for the kernel, a few seconds for the trees.

## 10 000 points, 8 tables, one draw: VecchiaGP

| | RMSE | nld | time |
|---|---|---|---|
| CatBoost | 0.328 | 0.304 | 2.5 s |
| hist. boosting | 0.339 | 0.337 | 0.4 s |
| VecchiaGP | 0.304 | 0.174 | 12 s |
| VecchiaGP on values and ranks | 0.300 | 0.146 | 18 s |

VecchiaGP is ahead on average, but CatBoost has the smaller error on 3 of the 8 (bike_sharing, diamonds, house_16h). The ranks
add little there, so there is no tabular VecchiaGP.

## Smooth functions

8 problems of `benchmarks/`, 500 points, noise 10 %, two draws: RMSE 0.168 against 0.177 for the default kernel, with the noise in both.
It costs nothing there. It is not the default because it has 4 D + 2 hyperparameters and is dense.

## Training

The generic settings (5 starts, up to 10000 iterations) reached a lower likelihood in 3 times the time. The kernel is
trained from one start, computed from the data, in logarithmic coordinates and at most 60 iterations; more iterations raise the likelihood
but not the accuracy. From 3000 points on, the 60 iterations run on a quarter of the data and 15 more on all: at 2000 points on 3 tables
this took 10 s instead of 26 s, RMSE 0.212 instead of 0.210.

Since 2026-12-26 it is 35 iterations, from 900 points on on half of them, at most 1250, then up to 15 on all (dev/training_speed_2.md).

## Tried and rejected

- Predictions of trees, out of fold, as inputs or as prior mean, and a weighted average of trees and GP: little or no gain once the
  kernel had the rough part, and training trees at every update.
- A kernel from the leaves of random trees; an L1 (Laplace product) kernel; five other sums of kernels.
- One length scale for a value and its rank, or for both parts; a penalty on the length scales.

## Limits

- On wine ExtraTrees is better (0.685 against 0.707 with 1000 points).
- The intervals are slightly too narrow: 93 to 94 % instead of 95 %.
- The noise has the same variance everywhere.
- Dense: up to about 5000 points on 4 cores. No gp2Scale, no Cartesian or Kronecker outputs.
- Columns without an order (names, categories) have to be encoded as numbers first; that was not tested.
- The trees were not tuned table by table. Tuning would bring them closer; how much was not measured, except that
  smaller steps improved scikit-learn's boosting on the development tables at 500 points (0.454 to 0.427).
