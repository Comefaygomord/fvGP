# From how many points on is SLE the better default?

*December 24, 2026. Code: [sle_crossover.py](sle_crossover.py). SLE is `SLEKernel(neighbors=10)` with 50 nonzeros per row of S; Matérn is fvGP's dense default kernel.*

**Result.** The switch is about cost: above **15 000 points in up to 3 dimensions** `GP` uses SLE. At that size both models take about as long to train, and the dense one already needs 11 GB of memory; at 20 000 points it was killed on a machine with 15 GB, where SLE needed 4. No number of points was found from which SLE is more accurate than a Matérn GP on the same data.

**In two dimensions `GridGP` replaces SLE** (added later the same day): at 20 000 points it trained in 15 s instead of 286 s with about half the error. See [Which model?](../docs/source/api/choosing.md) and [million_points_2d.md](million_points_2d.md).

**When SLE is worth it.** On a rough function, whose detail is as fine as the spacing of the points, SLE on all the data beats a dense GP on the part it can afford. On smooth functions it does not: there a Matérn GP on 1000 to 2000 random points is as accurate as SLE on 32 000, or better.

## Time of training

Measured after the dense and sparse speed-ups of the same week. 4 cores, one run, sparse LU without pymetis. A step is one likelihood and one gradient; SLE has no analytic gradient and takes 8 more likelihoods for it.

Seconds per step:

| n | Matérn | SLE 1-D | SLE 2-D | SLE 3-D | SLE 4-D |
|---|---|---|---|---|---|
| 2 000 | 0.2 | | 0.6 | | |
| 5 000 | 1.4 | | 1.5 | | |
| 10 000 | 8 | 1.9 | 3.0 | 12 | 37 |
| 15 000 | 23 | 3.2 | 5.4 | 32 | 116 |
| 20 000 | out of memory | | 7.8 | 72 | |

`GP.train(method="local", n_restarts=1)`, seconds (steps):

| n | Dimensions | Matérn | SLE |
|---|---|---|---|
| 10 000 | 1 | **30** (5) | 66 (33) |
| 10 000 | 2 | **49** (6) | 112 (34) |
| 10 000 | 3 | 136 (22) | **128** (9) |
| 15 000 | 1 | 144 (5) | **111** (30) |
| 15 000 | 2 | **115** (6) | 187 (31) |

SLE steps are cheaper in 1-D and 2-D, but it needs more of them. The number of steps depends on the data and the start, so these times locate the limit only roughly.

In 3 dimensions an SLE step costs more than a dense one (with pymetis, 10 000 points took 7 s instead of 12), so there the reason to switch is memory. In 4 dimensions it costs 4 to 5 times more, so there is no switch.

Memory at the peak of one step: Matérn 4.8 GB at 10 000 points, 9.3 GB at 14 000, 10.7 GB at 15 000, about six times the size of K. SLE at 20 000: 4.2 GB in 2-D, 3.6 GB in 3-D.

An earlier version of this note put the limit at 10 000. Its timings ran the dense algebra on one core by mistake, which made Matérn look about three times slower than it is.

## Accuracy

Error divided by the standard deviation of the function. Matérn: mean of 2 draws. SLE: 2 draws in 1-D and up to n = 8 000 in 2-D, otherwise mostly 1.

| Problem | Matérn 1 000 | Matérn 2 000 | Matérn 8 000 | SLE 8 000 | SLE 16 000 | SLE 32 000 |
|---|---|---|---|---|---|---|
| 1-D chirp with a jump | 0.045 | 0.034 | **0.021** | 0.032 | 0.032 | 0.033 |
| 2-D clusters | 0.071 | 0.055 | **0.026** | 0.12 | 0.12 | 0.11 |
| 2-D rough | 0.41 | 0.34 | 0.23 | 0.25 | 0.19 | **0.15** |
| 3-D Ishigami | 0.072 | 0.050 | **0.027** | 0.20 | 0.20 | |
| 6-D Hartmann | 0.20 | 0.15 | **0.083** | 0.38 (n = 4 000) | | |

With 50 nonzeros per row a point only sees its near neighbors. More data makes the neighborhoods smaller, which helps when the function varies at that scale and not otherwise.

## The rule in `GP`

| `kernel_function` | Kernel |
|---|---|
| `"auto"` or None | Matérn; SLE above 15 000 points in up to 3 dimensions, with a warning |
| `"matern"` | Matérn, always |
| `"sle"` | SLE, always |

- The automatic switch needs everything else at its default: no initial hyperparameters, `linalg_mode`, noise or mean function, gp2Scale, GPU or Cartesian/Kronecker mode. Existing scripts that set any of these keep their kernel.
- It is decided once, when the GP is built. Appending past the limit does not switch, because the hyperparameters would change meaning.
- `args={"sle_auto_min_points": n}` moves the limit; `np.inf` turns the switch off. The default is `fvgp.sle.AUTO_MIN_POINTS`. It was measured on a CPU, and a GPU would move it up.

## Not tested

Training from several starts at these sizes, 3-D training at 15 000 points, real data, more than one machine, and more nonzeros per row at large n. The Matérn kernel was trained on 1000 points and SLE on 2000, then refined in about 20 evaluations on all of them. On the rough function the dense GP's 95% intervals held only 70% of the points at n = 8 000, against 94% for SLE; training the dense GP on more points might fix that.
