# Training in half the time

Date: 2026-12-25. Before: master at e795c92, gpCAM at 483f174. Problems with noise 0.1 from `benchmarks/problems.py`, on a cloud
machine with 4 cores. Its timings vary, so read the factors as rough.

**Where the time went.** `choose_gp` spent about 85 % of its time on comparing the models: 5 parts of the data, 5 starts
and 3 kernels, all from the beginning. A single training spent it on evaluations of the likelihood that taught nothing:
starts that were behind and went on to the end, and L-BFGS-B, which first has to find the scale of the problem.

**What changed.**

1. *A known curvature.* Near its optimum the log-likelihood L of the log-hyperparameters t is a parabola. With its
   curvature H the step H^-1 grad L leads to the top at once, and grad L^T H^-1 grad L / 2 says what is left to gain. H is measured on few
   points, by differences of the gradient, and grows in proportion to the number of points. BFGS updates it on the way.
   Training ends when less than 0.01 is left to gain. (`fvgp/quasi_newton.py`)
2. *Points in steps.* A search on a quarter of the data, a few steps on half of them, the last ones on all. A dense
   likelihood costs n^3, so one step on half of the points costs an eighth.
3. *Starts are screened.* After the first, a start gets 15 iterations, and goes on only if it is ahead.
4. *Training goes on.* From one part of the data to the next in the comparison, from there to the chosen model, and
   from round to round of a loop that measures and trains, until there are 1.2 times more points than at the last search.
5. *Kernels at fixed points.* During training the additive, Matern-5/2, Gaussian and tabular kernels reuse what depends on x alone,
   their buffers and the exponential, and compute one triangle. (`on_points`)

**`choose_gp` with training**, seconds:

| problem | points | model | before | after | RMSE before | after |
|---|---|---|---|---|---|---|
| friedman (10-D) | 1000 | additive | 53.7 | 5.3 | 0.0231 | 0.0233 |
| mix20 (20-D) | 1000 | additive | 62.6 | 7.4 | 0.1711 | 0.1689 |
| terrain (2-D) | 5000 | gp | 34.5 | 18 to 19 | 0.1653 | 0.1653 |
| mix5 (5-D) | 20 000 | inducing | 33.9 | 19.5 | 0.0334 | 0.0335 |
| friedman | 20 000 | inducing | 42.7 | 16.4 | 0.0052 | 0.0052 |

28 trials with 100 or 200 points, one thread: 3.2 times faster, RMSE ratio 0.98 (geometric mean).
18 trials with 500 to 700 points (friedman, mix5, terrain, hartmann6, mix20, franke), one thread: 5.2 times faster, RMSE ratio 1.002,
NLPD 0.004 higher; the RMSE differs by more than 3 % in two trials (3.5 and 3.6 %, both higher).

**`train()` alone**, seconds on 4 threads:

| model | problem | points | before | after |
|---|---|---|---|---|
| GP | mix5 | 5000 | 21.6 | 10.4 |
| GP | terrain | 5000 | 25.7 | 10.6 |
| GP | friedman | 2500 | 11.5 | 3.4 |
| GP | california | 3000 | 28.7 | 7.6 |
| tabular | mix5 | 2000 | 27.2 | 15.2 |
| VecchiaGP | mix5 | 5000 | 6.2 | 3.2 |
| VecchiaGP | california | 5000 | 12.7 | 7.0 |
| VecchiaGP | mix20 | 3000 | 20.3 | 6.6 |
| VecchiaGP (5/2) | terrain | 5000 | 3.7 | 2.4 |
| InducingGP | mix5 | 5000 | 11.2 | 4.8 |
| InducingGP | friedman | 5000 | 14.1 | 5.8 |
| SLE | terrain | 1500 | 61.5 | 52.9 |

The VecchiaGP and InducingGP rows are means of 3 draws; RMSE within 1 % of before on average, the largest difference 5 %.

**gpCAM loops**, 12 seeds, one thread, time per run and median regret: expected improvement on hartmann6 3.05 -> 0.87 s
(0.080 -> 0.045), on branin 0.72 -> 0.38 s (0.0049 -> 0.0066); ucb on hartmann6 2.58 -> 0.79 s (0.083 -> 0.076). The new version was
worse in 18 of the 36 runs, better or equal in the others.

**Not halved.** One dense likelihood with its gradient above 2000 points (LAPACK), the SLE kernel, and what does not train: `ask()`,
predictions, gp2Scale.

**Tried and not kept.**

- Going on from the comparison alone with fewer than 500 points: the optimum of a slightly smaller sample was up to 7
  worse in log-likelihood (hartmann6). There it is one more start.
- Going on with the tabular kernel from less than half of the points: its limit of iterations is part of the model, and
  the RMSE rose from 0.043 to 0.051 (mix5, 5000 points).
