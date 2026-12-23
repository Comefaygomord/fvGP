# SLE on gp2Scale: first implementation, and how to choose the landmarks

*December 23, 2026. Follows [the design note](sle_u_transport_design.md). Code: [`fvgp/sle.py`](../fvgp/sle.py), tests: [`tests/test_sle.py`](../tests/test_sle.py). Numbers: [sle_landmark_benchmark.py](sle_landmark_benchmark.py) and [sle_scaling.py](sle_scaling.py).*

**Result.** The split K = S + U Uᵀ now runs in fvGP, with and without gp2Scale, and matches dense computations to 1e-7 or better in the tests. On a graph, where distances are not Euclidean, SLE has a quarter of the error of a Matérn kernel on the plane coordinates.

**Recommendation for the landmarks.** Use every training point (`"all"`). When S must be sparse it was the most accurate choice on three of six problems, within 3% of the best on two more,, and rebuilding K at each `tell()` cost about as much as one likelihood evaluation. If the kernel must stay fixed, use farthest-point landmarks, half as many as data points.

**Main limit.** On ordinary Euclidean problems SLE wants a large radius, which makes S dense. Forcing 90% of S to zero costs accuracy, and with clustered data the error bars become much too small.

## 1. Two changes from the design note

- **The far-field fit now holds from zero on.** A trapezoidal rule on the Gamma-mixture form of the Matérn kernel replaces the least-squares fit. Its error is below 1e-10 for every argument, so fixed landmarks need no lower bound on q. It uses 66 columns for Matérn 3/2, compressed to between 7 and 30 in the runs here.
- **The bump amplitude a is gone.** Only a/ℓ enters the kernel, so a and ℓ could not both be learned.

## 2. Five ways to choose landmarks

| Rule | Landmarks | After new data |
|---|---|---|
| `"all"` | every data point | K is recomputed |
| `farthest_point_landmarks` | each the farthest from those before | fixed; new points are appended |
| `"cover"` | each point with no landmark within a given spacing | fixed until a point falls outside, then recomputed |
| `kmeans_landmarks` | cluster centers (Euclidean only) | fixed |
| `random_landmarks` | random data points | fixed |

## 3. Accuracy when at most 10% of S is nonzero

400 training points, 500 test points, median of 3 random data sets. Error divided by the standard deviation of the function, so 1 means nothing was learned. All rules use 100 landmarks except where noted.

| Problem | Matérn, dense | Wendland, 10% | all (400) | farthest (200) | farthest | cover | k-means | random |
|---|---|---|---|---|---|---|---|---|
| 1-D chirp with a jump | 0.056 | 0.22 | **0.071** | 0.078 | 0.13 | 0.10 | 0.095 | 0.11 |
| 2-D clusters | 0.18 | 0.65 | 0.63 | 0.56 | **0.53** | 0.60 | 0.66 | 0.71 |
| 3-D Ishigami | 0.16 | 0.49 | **0.43** | 0.47 | 0.57 | 0.69 | 0.89 | 0.94 |
| 6-D Hartmann | 0.36 | 1.0 | **0.61** | 0.74 | 0.80 | 0.80 | 0.84 | 0.99 |
| 10-D Friedman | 0.060 | 1.0 | 0.72 | **0.71** | 0.88 | 0.95 | 1.0 | 1.0 |
| Graph with walls | 0.19 | 0.25 | 0.13 | **0.126** | 0.135 | 0.14 | – | 0.30 |

(bold: best sparse SLE. "Matérn" and "Wendland" see the plane coordinates of the graph nodes.)

- More landmarks help: the error grows from n to n/2 to n/4 to n/8 on most problems.
- At an equal number, farthest-point beats cover, k-means and random on most problems. k-means and random leave gaps.
- With all points as landmarks, SLE beats the Wendland kernel under the same limit on every problem, but barely in 2-D. In 6-D and 10-D the trained Wendland kernel kept only the diagonal and learned nothing, so those two wins say little.
- The limit is a maximum. In 3-D, cover used 6% and k-means 6% of S, which is part of why they do worse there.

**Without a limit on the radius** the picture changes. S is then dense in every Euclidean problem except the 1-D one, SLE is close to the dense Matérn kernel (worse in 3-D, 0.22 against 0.16), and the choice of landmarks matters little. On the graph SLE reaches 0.046 against 0.19.

**Calibration.** 95% intervals should contain 95% of the points. In the sparse regime they contain 85–95% in most cases, but only 39% (all) to 68% (farthest) on the 2-D clusters, where a quarter to two fifths of the test points lie outside every support. There farthest-point landmarks are the safer choice. The planned [test-point bumps](sle_test_point_bumps.md) address the covariances in such regions, not these intervals.

## 4. Cost under gp2Scale

Two workers on a 4-core machine, `"all"`, sparse LU, about 50 nonzeros per row, one run each.

| Case | assemble S | one likelihood | LU fill | `tell()` of 100 points |
|---|---|---|---|---|
| 2-D, n = 5 000 | 0.1 s | 0.3 s | 7× | 0.3 s |
| 3-D, n = 5 000 | 0.1 s | 0.8 s | 17× | 0.6 s |
| 6-D, n = 5 000 | 0.4 s | 5.8 s | 52× | 4.9 s |
| 2-D, n = 20 000 | 0.4 s | 2.2 s | 12× | 2.8 s |
| 3-D, n = 20 000 | 0.3 s | 13.6 s | 46× | 14.1 s |

- The factorization dominates, not S and not U. Sparse LU does not reuse the old factorization on an append either, so fixed landmarks save little: n/4 of them cut a `tell()` by 60% in 2-D with n = 20 000, by about a fifth in 3-D, and not measurably in 6-D.
- 2-D with n = 100 000 did not finish in the few minutes allowed, which covers several factorizations. Larger or higher-dimensional cases need the iterative solvers or a bigger machine.

## 5. Not tested

- Accuracy above 400 points. The 10% limit then leaves more neighbors per point, so the loss should shrink. That is expected, not measured.
- Training under gp2Scale with `mcmc`, a real cluster, a GPU, and real data sets.
- Three data sets per problem are too few to separate close results.
- Gradients for training are central differences of the likelihood, which is slow with many radii.
