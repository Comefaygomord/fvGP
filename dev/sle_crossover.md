# From how many points on is SLE the better default?

*December 24, 2026. Code: [sle_crossover.py](sle_crossover.py). SLE is `SLEKernel(neighbors=10)` with 50 nonzeros per row of S; Matérn is fvGP's dense default kernel.*

**Result.** SLE is faster from 1000 to 2000 points on in up to 3 dimensions, but no number of points was found from which it is more accurate than a Matérn GP on the same data. So the automatic switch is about cost: above **10 000 points in up to 3 dimensions**, where one dense likelihood takes 8 s and K 0.8 GB, `GP` uses SLE.

**When SLE is worth it.** On a rough function, whose detail is as fine as the spacing of the points, SLE on all the data beats a dense GP on the part it can afford. On smooth functions it does not: there a Matérn GP on 1000 to 2000 random points is as accurate as SLE on 32 000, or better.

## Time of one likelihood

Seconds, 4 cores, one run.

| n | Matérn | SLE 1-D | SLE 2-D | SLE 3-D | SLE 4-D | SLE 6-D |
|---|---|---|---|---|---|---|
| 1 000 | 0.04 | 0.03 | 0.03 | 0.06 | | |
| 2 000 | 0.2 | 0.07 | 0.10 | 0.17 | | 0.46 |
| 5 000 | 1.4–1.9 | 0.13 | 0.34 | 0.80 | 1.8 | 5.3 |
| 10 000 | 8–9 | 0.24 | 1.1 | 2.7 | 9.9 | |

The fill-in of the sparse LU grows with the dimension. From 4 dimensions on SLE is not faster, so there is no switch.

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
| `"auto"` or None | Matérn; SLE above 10 000 points in up to 3 dimensions, with a warning |
| `"matern"` | Matérn, always |
| `"sle"` | SLE, always |

- The automatic switch needs everything else at its default: no initial hyperparameters, `linalg_mode`, noise or mean function, gp2Scale, GPU or Cartesian/Kronecker mode. Existing scripts that set any of these keep their kernel.
- It is decided once, when the GP is built. Appending past the limit does not switch, because the hyperparameters would change meaning.
- `args={"sle_auto_min_points": n}` moves the limit; `np.inf` turns the switch off. The default is `fvgp.sle.AUTO_MIN_POINTS`. It was measured on a CPU, and a GPU would move it up.

## Not tested

Real data, more than one machine, and more nonzeros per row at large n. The Matérn kernel was trained on 1000 points and SLE on 2000, then refined in about 20 evaluations on all of them. On the rough function the dense GP's 95% intervals held only 70% of the points at n = 8 000, against 94% for SLE; training the dense GP on more points might fix that.
