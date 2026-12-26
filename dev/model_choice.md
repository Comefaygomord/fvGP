# Which model? How the automatic choice was set

`fvgp/model_choice.py`: rules first, then a comparison on held-out data. 4 CPU cores, 15 GB, December 2026.
The problems are those of `benchmarks/`, noise 10 %; error = RMSE against the true function / its standard deviation.

## Up to 5000 points: the dense GP

One draw each. VecchiaGP trains several times faster, but in 5 and more dimensions its error is larger.

| Problem | n | GP | VecchiaGP, nu = 3/2 | nu = 5/2 |
|---|---|---|---|---|
| mix5 | 2500 | 7.8 s, 0.0571 | 6.0 s, 0.0643 | 5.5 s, 0.0607 |
| mix5 | 5000 | 17.7 s, 0.0458 | 4.4 s, 0.0524 | 4.4 s, 0.0503 |
| borehole | 2500 | 9.2 s, 0.0202 | 5.1 s, 0.0265 | 6.9 s, 0.0244 |
| borehole | 5000 | 26.5 s, 0.0157 | 6.6 s, 0.0247 | 8.4 s, 0.0217 |
| friedman | 2500 | 13.9 s, 0.0283 | 7.8 s, 0.0387 | 5.9 s, 0.0316 |
| friedman | 5000 | 21.5 s, 0.0244 | 8.9 s, 0.0357 | 8.6 s, 0.0298 |
| chirp | 5000 | 13.1 s, 0.0149 | 3.0 s, 0.0153 | 2.9 s, 0.0125 |
| franke | 5000 | 10.3 s, 0.0166 | 2.9 s, 0.0186 | 3.1 s, 0.0162 |

The memory rule counts 6 matrices of n x n: what training takes at its peak (dev/sle_crossover.md).

## With a CUDA GPU: the dense GP from 2000 to 20 000 points (`"gp_gpu"`)

From dev/gpu_mixed_precision.md, on a Tesla T4: the default training takes 9 to 17 s at 10 000 points and 44 to 79 s at
20 000. Hence at most 20 000 points. The lower limit of 2000 points is a judgment: below, a few seconds are at stake.

`choose_model` on such a machine, 5 dimensions, 10 % noise, one draw, noise learned:

| n | chosen | training | error | taken from the card afterwards |
|---|---|---|---|---|
| 1000 | gp | 1.7 s | 0.0356 | |
| 10000 | gp_gpu | 13.8 s | 0.0176 | 1.5 GB |
| 20000 | gp_gpu | 45.1 s | 0.0140 | 5.4 GB |
| 21000 | vecchia52 | 19.1 s (4 CPU cores) | 0.0233 | |

The last column includes the memory that torch keeps reserved: up to 15 bytes per entry of K, so the rule asks for 14
free ones (matrices alone need less, see that file). The computer needed at most 4 bytes per entry; the rule asks for
24, because K itself, or a fallback to float64, takes more there. That number is an estimate.

`_free_gpu_memory` looks for the CUDA driver first. Without one this takes less than a millisecond, and torch is not
loaded; with one, the answer took 1.8 s.

## Two dimensions: GridGP from 300 000 points

| Problem | n | VecchiaGP, nu = 3/2 | nu = 5/2 | GridGP |
|---|---|---|---|---|
| phases | 100000 | 13.8 s, 0.0897 | 15.2 s, 0.0910 | 26.3 s, 0.0898 |
| terrain | 8000 | 3.3 s, 0.1238 | 3.2 s, 0.1274 | 47.1 s, 0.1239 |
| terrain | 100000 | 30.3 s, 0.0197 | 21.5 s, 0.0194 | 126.1 s, 0.0204 |
| wavy | 20000 | 5.4 s, 0.0326 | 5.8 s, 0.0288 | 18.3 s, 0.0362 |
| wavy | 100000 | 16.4 s, 0.0187 | 14.6 s, 0.0159 | 19.5 s, 0.0206 |
| wavy | 300000 |  | 35.3 s, 0.0138 | 40.3 s, 0.0141 |

GridGP takes nearly the same time for any number of points, so it wins beyond. The crossing itself rests on one problem.
`terrain` has almost no noise, which makes GridGP slow; other programs ran during its row with 100 000 points.
GridGP is never tried on a part of the data (`alone=True`): 1000 points cost it as much as a million.

## Smooth functions: `"additive"` and `"inducing"`

Measurements and limits in dev/smooth_functions.md.

## The comparison: nu = 3/2 or 5/2

8000 points, two draws, before the comparison left out one point at a time (dev/training_speed_2.md). The comparison sees 1250 points, the errors are those of the models trained on all.

| Problem | draw | error, nu = 3/2 | error, nu = 5/2 | chosen | error above the better one | time of the comparison |
|---|---|---|---|---|---|---|
| chirp | 0 | 0.0139 | 0.0117 | vecchia52 | 0 % | 4.5 s |
| franke | 0 | 0.0166 | 0.0154 | vecchia52 | 0 % | 4.3 s |
| wavy | 0 | 0.0493 | 0.0446 | vecchia52 | 0 % | 5.5 s |
| phases | 0 | 0.1179 | 0.1218 | vecchia | 0 % | 4.9 s |
| terrain | 0 | 0.1238 | 0.1274 | vecchia | 0 % | 4.6 s |
| ishigami | 0 | 0.0401 | 0.0323 | vecchia52 | 0 % | 7.2 s |
| hartmann6 | 0 | 0.1065 | 0.1036 | vecchia52 | 0 % | 10.3 s |
| borehole | 0 | 0.0211 | 0.0192 | vecchia52 | 0 % | 8.9 s |
| friedman | 0 | 0.0317 | 0.0272 | vecchia52 | 0 % | 13.0 s |
| field5 | 0 | 0.1104 | 0.1104 | vecchia | 0 % | 6.4 s |
| mix5 | 0 | 0.0474 | 0.0448 | vecchia52 | 0 % | 7.9 s |
| chirp | 1 | 0.0139 | 0.0114 | vecchia52 | 0 % | 4.2 s |
| franke | 1 | 0.0170 | 0.0157 | vecchia52 | 0 % | 3.9 s |
| wavy | 1 | 0.0475 | 0.0435 | vecchia52 | 0 % | 4.9 s |
| phases | 1 | 0.1342 | 0.1369 | vecchia | 0 % | 4.1 s |
| terrain | 1 | 0.1266 | 0.1298 | vecchia | 0 % | 5.6 s |
| ishigami | 1 | 0.0419 | 0.0339 | vecchia52 | 0 % | 5.2 s |
| hartmann6 | 1 | 0.1064 | 0.1053 | vecchia52 | 0 % | 9.8 s |
| borehole | 1 | 0.0233 | 0.0207 | vecchia52 | 0 % | 8.6 s |
| friedman | 1 | 0.0342 | 0.0292 | vecchia52 | 0 % | 12.2 s |
| field5 | 1 | 0.1018 | 0.1017 | vecchia52 | 0 % | 7.2 s |
| mix5 | 1 | 0.0517 | 0.0481 | vecchia52 | 0 % | 10.6 s |

- **In a tie nu = 5/2 is taken.** With 3/2 first, the same comparison lost 8 to 12 % on `franke` (twice) and `borehole`
  (once), where the difference is within its statistical error. The other way round there is little to lose: where 3/2
  is better, it is so by 2 to 3 %. This order was set after seeing the table, so the table is not an independent test of it.

Five problems that were not looked at before, 6000 points, one draw (seed 7), with this order:

| Problem | error, nu = 3/2 | error, nu = 5/2 | chosen | error above the better one |
|---|---|---|---|---|
| forrester (1-D) | 0.0085 | 0.0080 | vecchia52 | 0 % |
| mix3 | 0.0257 | 0.0246 | vecchia52 | 0 % |
| field3 | 0.0377 | 0.0394 | vecchia52 | 5 % |
| mix10 | 0.1763 | 0.1745 | vecchia52 | 0 % |
| field8 | 0.2106 | 0.2097 | vecchia52 | 0 % |

So the comparison finds the large differences and may miss one of a few percent.

## Up to 5000 points: the default kernel or "tabular"

The kernel is described and measured in dev/tabular.md. Mean over two draws of each problem, 1 thread; RMSE and CRPS are
geometric means, relative to the standard deviation of y and with its noise.

| Problems | choice | RMSE | CRPS | negative log density | coverage of 95 % |
|---|---|---|---|---|---|
| 10 real tables, 1000 points | always "gp" | 0.275 | 0.122 | 0.246 | 94.1 % |
| | always "tabular" | 0.269 | 0.116 | -0.064 | 93.5 % |
| | compared | 0.271 | 0.117 | -0.058 | 93.8 % |
| 8 problems of `benchmarks/`, 500 points | always "gp" | 0.177 | 0.094 | -0.351 | 94.8 % |
| | always "tabular" | 0.168 | 0.090 | -0.384 | 94.4 % |
| | compared | 0.170 | 0.091 | -0.387 | 94.6 % |

The comparison took "gp" 24 times of 36 and lasted 17 s for 1000 points and 3 to 33 inputs. "gp" is the first of the two, so that a
tie goes to the kernel with a quarter of the hyperparameters. Always taking "tabular" would have been slightly more accurate here.

## Limits

- The comparison sees at most 1000 training points. A model that only becomes better with more data is missed.
- The left-out points are drawn at random from the data: they say how well the model predicts where the data are.
- One CUDA GPU was measured, a Tesla T4. Apple GPUs are not used: they have no float64.
- With a GPU, a kernel registered for `problem.dense` still runs on the CPU, and only up to 5000 points.
