# One million points in 2-D on one computer

*December 24, 2026. Code: [fvgp/grid_gp.py](../fvgp/grid_gp.py), benchmark: [million_points_2d.py](million_points_2d.py).*

**Result.** `GridGP` trains on 1 000 000 points in 21 s and predicts mean and variance at 20 000 others in 3 s, on 4 cores of a 2.1 GHz Xeon, with 1.4 GB of memory and no GPU. A dense GP would need 8 TB for K alone. It is a separate class with its own kernel, not a mode of `GP`.

## Why it is possible

1. The Matérn kernel with ν = 1 is the covariance of the solution of (1 − a_x ∂²/∂x² − a_y ∂²/∂y²) u = white noise in 2-D, a = ℓ²/2 (Whittle 1954; Lindgren, Rue & Lindström 2011). On a grid its *precision* matrix Q = K⁻¹ is sparse, with 13 entries per row.
2. With y = A u + ε and A the bilinear interpolation, the posterior precision is P = Q + AᵀV⁻¹A. The data enter only through AᵀV⁻¹A, AᵀV⁻¹y and yᵀV⁻¹y, sums computed once in O(n).
3. P is factored exactly by nested dissection (George 1973), in O(M^1.5) operations for M nodes. Likelihood: log|K+V| = log|P| − log|Q| + log|V|. Gradient and variances: the entries of P⁻¹ at the nonzeros of P, from one pass back through the factor.

So n costs one pass; everything after depends on the grid.

## Time

`python dev/million_points_2d.py n nodes noise`: an exact draw of the kernel (ℓ = 0.08 and 0.15, variance 1), one run each, on a machine shared with other work.

| n | Nodes per axis | Noise variance | Training | First prediction | Peak memory |
|---|---|---|---|---|---|
| 100 000 | 254 | 0.05 | 10 s | 0.7 s | 1.3 GB |
| 1 000 000 | 510 | 0.05 | 21 s | 2.6 s | 1.4 GB |
| 4 000 000 | 510 | 0.05 | 28 s | 2.7 s | 1.5 GB |
| 1 000 000 | 1022 | 0.05 | 50 s | 11.8 s | 4.2 GB |
| 1 000 000 | 510 | 0.0001 | 46 s | 2.7 s | 1.4 GB |

On a Windows 11 laptop processor (Intel Core Ultra 5 226V, 8 cores, 4 GB of memory free), the same hyperparameters came out in 20 s for 100 000 points and **38 s for 1 000 000**, with 1.2 GB at the peak.

The peak includes drawing the data, which dominates at 254 and 510 nodes.

## Error against the exact GP with the same kernel

n = 8 000, same hyperparameters, 3 000 test points, dense Cholesky as reference:

| Nodes per axis | Log-likelihood difference | Mean: RMS difference / posterior sd | Largest sd difference | RMSE on the truth (exact: 0.1285) |
|---|---|---|---|---|
| 126 | −17 | 14 % | 23 % | 0.1295 |
| 254 | −0.5 | 2.6 % | 6.7 % | 0.1287 |
| 510 | −0.6 | 0.5 % | 2.3 % | 0.1285 |

At n = 10⁶ there is no exact reference. Against the true field:

| Nodes | Noise variance | RMSE | Predicted sd | 95 % intervals hold |
|---|---|---|---|---|
| 510 | 0.05 | 0.0361 | 0.0369 | 95.5 % |
| 510 | 0.0001 | 0.0121 | 0.0143 | 97.0 % |

## Limits

- **The grid is the approximation.** It misses detail finer than its spacing; `grid_error()` gives the size. When that exceeds the noise, as in the last row, more nodes would use the data better, and `train` warns. Predictions include the variance of the missing detail; without it the intervals of the last row held 68 %.
- **Two dimensions only**, and a Matérn kernel with ν = 1 only. fvGP's default is ν = 3/2, which is smoother. Integer ν above 1 would fit the same method with wider stencils; ν = 3/2 has no sparse precision and would need a rational approximation.
- No custom kernels, mean or noise functions, no gpCAM connection yet.
- Data far from uniform cost nothing extra in time, but the grid spacing is the same everywhere, so detail inside a small dense cluster can be missed.

## Sources

- F. Lindgren, H. Rue, J. Lindström (2011), [An explicit link between Gaussian fields and Gaussian Markov random fields: the SPDE approach](https://researchportal.bath.ac.uk/en/publications/an-explicit-link-between-gaussian-fields-and-gaussian-markov-rand/).
- A. George (1973), [Nested dissection of a regular finite element mesh](https://courseflow.cs.illinois.edu/course/cs556-f24/file-version/5c7b2427f546bded63c35adb25461df08ed52da8/handouts/george_1973_nest_diss.pdf).
