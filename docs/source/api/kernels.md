# Kernels

```{eval-rst}
.. automodule:: fvgp.kernels
    :members:
```

## Kernels for smooth functions and many inputs

```python
gp = GP(x_data, y_data, kernel_function="additive")     # or "matern52", "rbf"
```

```{eval-rst}
.. automodule:: fvgp.smooth_kernels
    :members: StationaryKernel, AdditiveKernel
```

## Tables of real data

`GP(x, y, kernel_function="tabular")`.

```{eval-rst}
.. automodule:: fvgp.tabular
    :members:
    :special-members: __call__
```

## Sparse landmark embedding (SLE)

```{eval-rst}
.. automodule:: fvgp.sle
    :members:
```
