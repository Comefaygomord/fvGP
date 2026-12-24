# GridGP

A Gaussian process for millions of points in two dimensions, on an ordinary computer.

```python
from fvgp import GridGP

gp = GridGP(x_data, y_data)          # x_data: (n, 2)
gp.train()
mean = gp.posterior_mean(x_pred)["m(x)"]
variance = gp.posterior_covariance(x_pred, variance_only=True)["v(x)"]
```

```{eval-rst}
.. automodule:: fvgp.grid_gp
    :members: GridGP, choose_gp, matern1, grid_sizes
```
