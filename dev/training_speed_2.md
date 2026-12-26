# Choosing and training again two to five times faster, up to 5000 points

Date: 2026-12-26. Before: master at 6e31dfa, the state described in `training_speed.md`. Problems with noise 0.1 from
`benchmarks/problems.py`, on a cloud machine with 4 cores. Its timings vary by up to a factor of 1.5, so read the factors as rough.

**What changed.**

1. *One training per model instead of five.* The comparison of `choose_gp` trained every model on five parts of the
   data. A GP can leave out one observation at a time without a new factorization: with a = (K + V)^-1 (y - m) and
   q = diag((K + V)^-1), the prediction of y_i from the others is y_i - a_i / q_i with the variance 1 / q_i (Rasmussen and Williams 2006,
   eqs. 5.10 to 5.12). `GP.leave_one_out`, `VecchiaGP.leave_one_out`, `InducingGP.leave_one_out`. The training of the comparison is then
   also that of the chosen model, up to 300 points.
2. *A weak prior on the length scales*, for up to 500 points and the GPs of `choose_gp` (`fvgp/weak_prior.py`): Student's t of
   log(length scale / typical value). With few points the likelihood has several maxima, some of them at absurd length scales. With the prior,
   two starts are enough instead of five. One start is not: in some of 108 draws the error was then up to 3.7 times larger.
3. *The comparison in two rounds:* 300 points for all models, then half of the data (at most 1250 points) for those that are not clearly behind,
   from where they ended before. 300 points alone picked the wrong model too often at 2000 points and more (error up to 25 % larger).
4. *A small step that gained what the parabola promised is the last one.* Its gradient would only confirm it. With more than 500 points
   training also stops when less than 0.03 per hyperparameter is left to gain in log-likelihood; the posterior distribution of k
   hyperparameters is on average k / 2 below its maximum.
5. *InducingGP* takes all its inducing points already for the steps on 4000 points: its optimum depends on their number.
6. *The tabular kernel* takes at most 35 iterations (was 60), from 900 points on on half of them, and works in logarithms with few points too.
   Its noise is at least 1e-4 of the variance of y (was 1e-6). Tables repeat lines, and from exact repetitions the noise
   was learned to be almost 0: a line that came back with another value had a mean log density of -179.

**`choose_gp` with training**, new draws that were not used to find the settings, old and new version by turns, one thread each:

| points | trials | time (geometric mean) | total seconds | RMSE (geometric mean) | largest | NLPD |
|---|---|---|---|---|---|---|
| 200 | 32 | 5.6 times faster | 122.7 -> 22.0 | -0.8 % | +25 % | +0.030 |
| 500 | 15 | 2.7 times | 69.7 -> 26.1 | -2.5 % | +4 % | -0.013 |
| 1000 | 14 | 2.5 times | 89.3 -> 36.9 | +0.9 % | +11 % | +0.003 |
| 2000 | 14 | 2.5 times | 202.6 -> 78.9 | -0.3 % | +2 % | -0.006 |

The mean NLPD at 200 points is that of one trial (concrete, +1.42), again a table with repeated lines. The trials with 2000 points were also used to
find the settings of rounds 3 and 6, so expect a little less there. The larger differences of the error come from another choice of the
model. With 4 threads and many points, one draw each:

| problem | points | seconds before | after | factor | RMSE before | after |
|---|---|---|---|---|---|---|
| california | 5000 | 52.7 | 16.4 | 3.2 | 0.3790 | 0.3761 |
| friedman | 5000 | 14.3 | 6.7 | 2.1 | 0.0097 | 0.0097 |
| mix5 | 5000 | 48.9 | 7.0 | 7.0 | 0.0365 | 0.0381 |
| terrain | 5000 | 16.1 | 13.7 | 1.2 | 0.1674 | 0.1675 |
| california | 15000 | 29.3 | 27.3 | 1.1 | 0.4010 | 0.3916 |
| friedman | 20000 | 16.0 | 13.9 | 1.2 | 0.0044 | 0.0046 |
| mix5 | 20000 | 15.1 | 14.9 | 1.0 | 0.0268 | 0.0268 |
| terrain | 20000 | 12.0 | 10.3 | 1.2 | 0.0682 | 0.0682 |

**What it does not do.** With 15 000 and 20 000 points hardly anything was gained: a few evaluations on all the data are most of the time.
In another draw of california with 15 000 points the new version took 48 s instead of 22 s, with an error 2.6 % larger: it chose InducingGP instead of
VecchiaGP, and training needed more than 50 evaluations, because a much better
optimum (log-likelihood -9135 instead of -10 434) appears late. One dense likelihood, predictions, SLE and gp2Scale take as long as before.

**Tried and dropped.** Averaging the models by their scores: lower NLPD, same RMSE. Searching on 200 of 500 points: faster, but the additive kernel ended in a
worse optimum (friedman, error +25 %). Starting the tabular kernel from the result with the prior: error up to 15 % larger on california.
A prior on the noise: no effect on the repeated lines.
