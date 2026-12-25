# Smooth functions and many inputs: what was measured

`fvgp/smooth_kernels.py` (`kernel_function="additive"`, `"matern52"`, `"rbf"`) and `fvgp/inducing_gp.py` (`InducingGP`).
The formulas are in the module docstrings. 4 CPU cores, December 2026.

The question was why BoTorch (dense) and SVGP (many points) had smaller errors than fvGP on smooth functions, most of all in
20 dimensions. The cause is the kernel. BoTorch's default is Gaussian, fvGP's is Matern-3/2, which expects a rougher
function. A Gaussian kernel alone brings fvGP level with BoTorch; one more kernel per input goes further, because functions
of one input are learned from all the points.

Papers: Duvenaud, Nickisch, Rasmussen, *Additive Gaussian Processes*, https://arxiv.org/abs/1112.4394; Titsias, *Variational
learning of inducing variables in sparse Gaussian processes*, https://proceedings.mlr.press/v5/titsias09a.html. No code was
taken from another library.

The error is the RMSE against the true function / its standard deviation (real data: against the measured values).
`smooth_D`, `wavy_D`, `step_D` depend on 6 inputs at most and are close to a sum of functions of one or two inputs, the last one with a
jump; `ridge_D` has waves along oblique directions, so no input stands alone. The others are in `benchmarks/problems.py`.
Noise: 10 %.

## 1000 points: `"additive"` against BoTorch

Three draws, one core per run; mean error, median training time. The error of the additive kernel is smaller on 13 of 17
problems and in 42 of 51 trials; the geometric mean of the ratios is 0.76. The mean negative log density is -0.28 against -0.13.

| Problem | `"additive"` | BoTorch | default (Matern-3/2) |
|---|---|---|---|
| smooth_20 | **0.0228**, 16 s | 0.0514, 40 s | 0.0634, 14 s |
| wavy_20 | **0.0386**, 26 s | 0.0976, 113 s | 0.1220, 4 s |
| step_20 | **0.1624**, 45 s | 0.2964, 57 s | 0.2709, 5 s |
| mix20 | **0.1762**, 18 s | 0.2489, 143 s | 0.2468, 7 s |
| ridge_20 | **0.4909**, 28 s | 0.5110, 22 s | 0.5069, 6 s |
| field20 | 0.5370, 27 s | 0.5354, 4 s | **0.5329**, 2 s |
| friedman | **0.0225**, 11 s | 0.0357, 33 s | 0.0432, 2 s |
| borehole | **0.0247**, 6 s | 0.0271, 32 s | 0.0293, 1 s |
| smooth_6 | **0.0175**, 7 s | 0.0516, 7 s | 0.0635, 2 s |
| ridge_6 | 0.0826, 7 s | **0.0754**, 19 s | 0.0967, 3 s |
| hartmann6 | 0.2300, 13 s | **0.2273**, 9 s | 0.2368, 2 s |
| franke | **0.0274**, 8 s | 0.0297, 6 s | 0.0298, 1 s |
| forrester | 0.0125, 3 s | **0.0121**, 5 s | 0.0170, 1 s |
| concrete | **0.2441**, 37 s | 0.3042, 8 s | 0.2732, 11 s |
| airfoil | **0.2274**, 11 s | 0.2574, 11 s | 0.2362, 2 s |
| wine | **0.7908**, 15 s | 0.8212, 18 s | 0.8167, 4 s |
| california | **0.4951**, 11 s | 0.5268, 12 s | 0.5113, 2 s |

## 20 000 points: `InducingGP` against SVGP and `VecchiaGP`

SVGP is GPyTorch's, 512 inducing points that move, 1500 steps of Adam in batches of 1024, with a Gaussian or a Matern-3/2 kernel.

Two draws (one for the SVGP with a Matern kernel), two cores per run. The better of InducingGP and VecchiaGP is ahead of both SVGPs on
all ten problems.

| Problem | InducingGP | SVGP, Gaussian | SVGP, Matern (1 draw) | VecchiaGP, 3/2 | VecchiaGP, 5/2 |
|---|---|---|---|---|---|
| smooth_10 | **0.0047**, 22 s | 0.0200, 69 s | 0.0323, 71 s | 0.0431, 20 s | 0.0393, 17 s |
| smooth_20 | **0.0058**, 37 s | 0.0293, 81 s | 0.0361, 67 s | 0.0440, 43 s | 0.0400, 28 s |
| wavy_6 | **0.0060**, 17 s | 0.0418, 70 s | 0.0578, 70 s | 0.0547, 16 s | 0.0521, 22 s |
| friedman | **0.0055**, 23 s | 0.0181, 61 s | 0.0227, 70 s | 0.0288, 14 s | 0.0250, 15 s |
| step_10 | **0.1189**, 41 s | 0.2294, 71 s | 0.2179, 80 s | 0.1686, 20 s | 0.1716, 26 s |
| mix20 | **0.1234**, 77 s | 0.1554, 76 s | 0.1717, 65 s | 0.2084, 39 s | 0.2053, 42 s |
| ridge_10 | 0.1854, 88 s | 0.1157, 66 s | 0.1572, 73 s | **0.1048**, 16 s | 0.1060, 15 s |
| hartmann6 | 0.2390, 29 s | 0.1368, 66 s | 0.1435, 86 s | 0.0808, 12 s | **0.0775**, 11 s |
| field5 | 0.1754, 35 s | 0.1541, 64 s | 0.1614, 79 s | 0.0770, 10 s | **0.0765**, 9 s |
| california | 0.4666, 41 s | 0.4887, 72 s | 0.4759, 78 s | **0.3745**, 30 s | 0.3825, 36 s |

## Few points

Mean over the draws of (RMSE / RMSE of the better of the two kernels - 1), and the median negative log density (lower is better).
17 problems of the first table and 10 others that were not looked at while the kernel was built.

| n | trials | default: excess RMSE | `"additive"`: excess RMSE | default: nld | `"additive"`: nld |
|---|---|---|---|---|---|
| 20 | 34 + 20 others | 11 %, 7 % | 4 %, 9 % | 2.16, 1.27 | 4.86, 1.34 |
| 60 | 34 + 20 others | 32 %, 26 % | 3 %, 3 % | 1.07, 0.67 | 1.14, 0.91 |
| 200 | 34 + 20 others | 51 %, 24 % | 2 %, 0 % | 0.36, 0.20 | 0.18, 0.03 |
| 1000 | 10 others | 31 % | 0 % | -0.26 | -0.41 |

With 60 points and fewer the additive kernel has smaller errors, but its error bars are too narrow. Hence `choose_gp` does not
use it below 30 points, where nothing can be compared.

## The choice in `choose_gp`

Up to 2500 points: 12 problems, 700 points, two new draws, candidates `"additive"`, `"gp"`, `"tabular"`. Mean excess RMSE over the
best of the three: always additive 4 %, always the default 50 %, always tabular 25 %, chosen 4 %, at worst 29 %. The
comparison takes 11 to 32 s on one core. It looks at the density, not at the RMSE, so it can prefer a model with better error bars.
With 60 points it picks the default kernel in more than half of the trials, for the same reason.

20 000 points: the nine synthetic problems of the table above, two draws each. The comparison on 1250 points took InducingGP on the
six where it is better, VecchiaGP on `ridge_10`, `hartmann6` and `field5`: right in 18 of 18 trials. With 5000 points it chose the
same class every time.

## Training time of `"additive"`

5000 points, one draw, 4 cores, against the default kernel. InducingGP on the same data, with 2 cores: mix5 15 s, 0.0422; friedman 17 s,
0.0087; mix20 55 s, 0.1432; smooth_20 33 s, 0.0090; step_20 47 s, 0.1297. Because of the minutes in this table, `choose_gp` takes
InducingGP instead of the additive kernel above 2500 points; that number is a judgment between these and the table for 1000 points.

| Problem | `"additive"` | default (Matern-3/2) |
|---|---|---|
| mix5 | **0.0355**, 105 s | 0.0457, 24 s |
| friedman | **0.0106**, 103 s | 0.0245, 23 s |
| mix20 | **0.1076**, 183 s | 0.1529, 63 s |
| smooth_20 | **0.0091**, 151 s | 0.0357, 45 s |
| step_20 | **0.1111**, 506 s | 0.1856, 49 s |

## Tried and rejected

- One variance for every input instead of one for the sum: twice as many variances to learn, errors the same or larger.
- Other settings of the training (one start, five, logarithmic from the first step): no better on average, so `GP.train` is unchanged.
- In `InducingGP`, K_uf W K_fu instead of triangular solves for every block: K_uu is nearly singular and the result
  drowned in round-off.

## Limits

- `"additive"` has 2 D + 2 hyperparameters. From fewer than about 100 points it is often too sure of itself.
- Its kernel is computed on the CPU, also with `compute_device="gpu"`. No gp2Scale, no Cartesian or Kronecker outputs.
- `InducingGP` cannot follow fine detail in many dimensions with 500 points: `ridge_10`, `hartmann6`, `field5`, `california` above. On `hartmann6`
  1000 inducing points at the same hyperparameters gave 0.237 instead of 0.250, so more of them are no cure; `VecchiaGP` is.
