# VecchiaGP

A Gaussian process for tens of thousands of points in any number of dimensions, on an ordinary computer.

```python
from fvgp import VecchiaGP

gp = VecchiaGP(x_data, y_data)       # x_data: (n, D); the noise variance is learned
gp.train()
mean = gp.posterior_mean(x_pred)["m(x)"]
variance = gp.posterior_covariance(x_pred, variance_only=True)["v(x)"]
```

Every point is conditioned on its nearest neighbors only, 30 in training and 200 in predictions. More are more
accurate and slower: `neighbors`, `prediction_neighbors`. Two more settings for accuracy:

- `VecchiaGP(..., nu=2.5)` uses a smoother Matérn kernel. Train both and keep the one with the higher
  `log_likelihood()`.
- `posterior_mean(x_pred, exact=True)` uses all the data. It pays off in about 6 dimensions and more, and takes some
  seconds to half a minute at 20 000 points, once for every change of the data.

gpCAM uses it through `gpcam.VecchiaGPOptimizer`, with `ask()`, `tell()` and `train()`.

```{eval-rst}
.. automodule:: fvgp.vecchia_gp
    :members: VecchiaGP, matern
```
