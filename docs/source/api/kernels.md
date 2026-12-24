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

## Sparse landmark embedding (SLE)

```{eval-rst}
.. automodule:: fvgp.sle
    :members:
```
