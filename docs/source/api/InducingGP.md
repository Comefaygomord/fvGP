# InducingGP

A Gaussian process for thousands to a hundred thousand points of a **smooth** function, in few or many dimensions, on an ordinary computer.

```python
from fvgp import InducingGP

gp = InducingGP(x_data, y_data)      # x_data: (n, D); the noise variance is learned
gp.train()
mean = gp.posterior_mean(x_pred)["m(x)"]
variance = gp.posterior_covariance(x_pred, variance_only=True)["v(x)"]
```

The model is a smooth function of all inputs plus one smooth function per input. The first is described by its values at some
hundred *inducing points* spread over the data, the others are treated exactly. The error falls and the time grows with
`inducing_points` (default 500).

Functions with jumps, kinks or fine detail are not for this class: use [VecchiaGP](VecchiaGP.md), or let
[choose_gp](choosing.md) compare the two. Up to a few thousand points `GP(x, y, kernel_function="additive")`, a
[very similar model](kernels.md), needs no approximation.

`log_likelihood()` is a lower bound of the log marginal likelihood. Compare it between two `InducingGP`s on the
same data, not with the likelihood of another class.

gpCAM uses it through `gpcam.InducingGPOptimizer`, with `ask()`, `tell()` and `train()`.

```{eval-rst}
.. automodule:: fvgp.inducing_gp
    :members: InducingGP
```
