# Which model?

```python
from fvgp import choose_gp

gp = choose_gp(x_data, y_data, noise_variances=noise)
gp.train()
gp.posterior_mean(x_pred)["m(x)"]
```

`choose_gp` first applies the rules of this table. Where several models are left, it trains them on 300 of the points, lets them predict each point from all the others (`leave_one_out`), and takes the one with the highest predictive density; from 900 points on, those that are not far behind are compared again on half of the points, at most 1 250. Not only the errors matter: the error bars have to be honest, too. A difference within its statistical error is ignored. `choose_model` does the same and tells why:

```python
from fvgp import choose_model

choice = choose_model(x_data, y_data)
choice.model.name, choice.reason, choice.scores
```

| Data | Models | Names |
|---|---|---|
| Up to 5 000 points, one output | Dense [GP](GP.md): the [additive kernel](kernels.md) for smooth functions and many inputs (30 to 2 500 points; [InducingGP](InducingGP.md) beyond, which trains faster), Matérn ν = 3/2, or the [tabular kernel](kernels.md) for tables of real data: skewed or repeated inputs, steps in the output; compared on the data | `"additive"`, `"gp"`, `"tabular"`, `"inducing"` |
| 2 000 to 20 000 points, one output, with a CUDA GPU (pytorch or cupy installed) that has room for them | The GP with Matérn ν = 3/2 on the GPU, compared with models on the CPU: the additive kernel up to 2 500 points and InducingGP above, the tabular kernel up to 5 000 | `"gp_gpu"`, `"additive"`, `"tabular"`, `"inducing"` |
| More than 5 000 points (or too many for the free memory), one output | [VecchiaGP](VecchiaGP.md): Matérn ν = 3/2 or 5/2, nearest neighbors; [InducingGP](InducingGP.md) for smooth functions; compared on the data | `"vecchia52"`, `"vecchia"`, `"inducing"` |
| 2 dimensions, 300 000 points or more, one output | [GridGP](GridGP.md): Matérn ν = 1 on a grid | `"grid"` |
| Fewer than 30 points, several outputs, inputs that are not vectors | GP | `"gp"` |
| Large data on a distance of your own | GP with the sparse SLE kernel | by hand: `kernel_function=SLEKernel(distance=...)` |
| A cluster of computers, compactly supported kernels | GP with `gp2Scale=True` | `GP` |

## By hand

```python
gp = choose_gp(x_data, y_data, model="vecchia52", neighbors=50)     # a name, and arguments of that class
gp = choose_gp(x_data, y_data, kernel_function=my_kernel)           # an argument of GP means a GP
gp = GP(x_data, y_data)                                             # or the class itself, which never changes
```

In gpCAM, `AutoOptimizer` makes the same choice in its `ask`/`tell`/`train` loop, and again as the data grow.

## Adding a model

```python
from fvgp import GP, Model, register_model

register_model(Model("mine", GP, suits=lambda problem: problem.simple and problem.dense,
                     kwargs={"kernel_function": "..."}))
```

`suits` sees the number of points `n`, of dimensions `D` and of `outputs`, the free `memory`, and `gpu_memory`, that of a CUDA GPU or 0. From then on `choose_gp` compares it with the other candidates. Any class works that learns its noise and has `train`, `posterior_mean` and `posterior_covariance` with the results of `GP`.

## Does it choose well?

Up to 5 000 points: on 10 real tables with 1 000 points, two draws each, the error (RMSE) relative to the standard deviation of y was 0.275 with `"gp"`, 0.269 with `"tabular"` and 0.271 with the one chosen; CatBoost, a library of boosted trees, had 0.308.

Above: 8 000 points, noise 10 %, error (RMSE) of the two candidates on 11 problems of `benchmarks/`, two draws each, are in `dev/model_choice.md`, with the measurements behind the limits of 5 000, 20 000 (on a GPU) and 300 000 points.

## When to use VecchiaGP

Training time and error, 4 CPU cores, one run each, known noise except for GPBoost. More in `dev/vecchia.md`.

| Problem | Points | VecchiaGP | GPBoost (Vecchia) | GP |
|---|---|---|---|---|
| 3-D, smooth | 5 000 | 6.6 s, 0.030 | 3.1 s, 0.035 | 65 s, 0.030 |
| 6-D | 5 000 | 4.8 s, 0.114 | 5.4 s, 0.146 | 28 s, **0.099** |
| 10-D | 5 000 | 3.9 s, 0.020 | 8.8 s, 0.022 | 86 s, 0.020 |
| 6-D | 20 000 | 6.6 s, **0.064** | 28.5 s, 0.098 | |
| 10-D | 20 000 | 6.5 s, 0.017 | 66.4 s, 0.017 | |
| 6-D | 100 000 | 18.5 s, 0.038 | | |

Use `GP` below a few thousand points, for your own kernel, mean or noise function, several outputs, inputs that are not vectors, entropies and gradients of the posterior.

## When not to use GridGP

- The function has detail finer than the grid: `train` warns, and `nodes=1022` refines the grid.
- You need the entropies and other information measures, gradients of the posterior, MCMC, or gpCAM.
- There are more or fewer than two input dimensions.
- There are fewer than about 300 000 points: `VecchiaGP` is then as fast or faster, and on smooth functions more accurate.
