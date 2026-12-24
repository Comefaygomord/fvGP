# Which model?

```python
from fvgp import choose_gp

gp = choose_gp(x_data, y_data, noise_variances=noise)
gp.train()
gp.posterior_mean(x_pred)["m(x)"]
```

`choose_gp` applies this table. `GP(...)` never becomes a `GridGP` by itself, because the two classes do not offer the same methods; it warns when `GridGP` would suit the data better.

| Data | Model | How to get it |
|---|---|---|
| 2 dimensions, more than 5 000 points, one output | [GridGP](GridGP.md): Matérn ν = 1 on a grid | `choose_gp`, `GridGP` |
| Up to 15 000 points, any dimension | Dense [GP](GP.md): Matérn ν = 3/2 | `choose_gp`, `GP` |
| 1 or 3 dimensions, more than 15 000 points | GP with the sparse SLE kernel | `choose_gp`, `GP` |
| A cluster of computers, compactly supported kernels | GP with `gp2Scale=True` | `GP` |
| Your own kernel, mean or noise function, several outputs, gpCAM | GP | `GP`, or `choose_gp` with that argument |

`choose_gp` returns a `GP` as soon as it gets any other argument of `GP`.

## Why 5 000 points

Training and error in two dimensions, on an exact draw of a Matérn field with ν = 1 and known noise. That is the kernel of `GridGP`, which favors it a little. 4 CPU cores, 15 GB of memory, one run each; `GP` trained from one start instead of its default five.

| Points | GP: training | GP: error | GridGP: training | GridGP: error |
|---|---|---|---|---|
| 2 000 | 7 s | 0.206 | 11 s | 0.204 |
| 5 000 | 24 s | 0.154 | 14 s | 0.153 |
| 10 000 | 147 s | 0.126 | 15 s | 0.125 |
| 20 000 | 286 s (SLE) | 0.189 | 15 s | 0.103 |
| 100 000 | out of memory (SLE, default start) | | 19 s | 0.066 |
| 1 000 000 | out of memory | | 20 s | 0.036 |

On functions that are not Matérn fields (error divided by the standard deviation of the function, mean of 2 draws):

| Problem | GP, 8 000 points | GridGP, 8 000 points | GridGP, 32 000 points |
|---|---|---|---|
| Smooth, points in clusters | **0.026** | 0.029 | 0.015 |
| Rough | 0.231 | **0.225** | 0.123 |

There the GP was trained on 1 000 of the points. On the smooth function it is slightly better for the same points, because its kernel is smoother; `GridGP` can use many more points.

## When not to use GridGP

- The function has detail finer than the grid: `train` warns, and `nodes=1022` refines the grid.
- You need the entropies and other information measures, gradients of the posterior, MCMC, or gpCAM.
- There are more or fewer than two input dimensions.
