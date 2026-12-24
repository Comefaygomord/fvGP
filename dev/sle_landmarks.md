# SLE on gp2Scale: first implementation, and how to choose the landmarks

*December 24, 2026. Follows [the design note](sle_u_transport_design.md). Code: [`fvgp/sle.py`](../fvgp/sle.py), tests: [`tests/test_sle.py`](../tests/test_sle.py). Numbers: [sle_comparison.py](sle_comparison.py) and [sle_scaling.py](sle_scaling.py); [sle_landmark_benchmark.py](sle_landmark_benchmark.py) for the case without a limit on S.*

**Result.** The split K = S + U Uᵀ runs in fvGP, with and without gp2Scale, and matches dense computations to 1e-7 or better in the tests.

**Recommendation.** `SLEKernel(neighbors=10)`: every data point is a landmark, and the radius of each one is proportional to the distance to its 10th nearest data point. In 30 data sets (6 problems, 5 draws) its error was on average within 3% of the best of 20 variants, against 42% above the best for every point with one common radius, and its error bars stayed close to right on every problem. One likelihood takes 0.9 to 1.5 times as long.

**Main limit.** With 50 nonzeros per row of S, SLE beats the dense Matérn kernel only on the graph, where distances are not Euclidean. On the Euclidean problems the dense Matérn kernel is ahead: by 9% in 1-D, by factors of 2.4 to 17 in 2-D to 10-D.

## 1. Two changes from the design note

- **The far-field fit now holds from zero on.** A trapezoidal rule on the Gamma-mixture form of the Matérn kernel replaces the least-squares fit. Its error is below 1e-10 for every argument, so fixed landmarks need no lower bound on q. It uses 66 columns for Matérn 3/2, compressed to between 7 and 30 in the runs here.
- **The bump amplitude a is gone.** Only a/ℓ enters the kernel, so a and ℓ could not both be learned.

## 2. The candidates

| Rule | Landmarks | Time to choose n/2 of them (n = 20 000, 2-D) |
|---|---|---|
| all | every data point | 0 |
| farthest | each the farthest from those before | 4 s |
| k-means++ | drawn with probability ∝ squared distance to those before | 6 s |
| cover | each point with no landmark within a given spacing | 32 s, including the search for a spacing that gives n/2 |
| k-means | cluster centers (Euclidean only) | 0.3 s |
| random | random data points | 0 s |

The choice is made once, a likelihood hundreds of times. **+knn** is the second ingredient: landmark l gets the radius r·s_l, with s_l the distance to its 10th nearest data point, instead of r. It was combined with all and farthest only.

## 3. Comparison at equal numbers of landmarks

1000 training points, 500 test points, 5 draws per problem, 645 runs. Every rule has the same number of landmarks, the same limit of 50 nonzeros per row of S, one radius (or factor) for all dimensions, and the same optimizer. The criterion, for a rule to win: small error, honest error bars, then time.

Error divided by the standard deviation of the function, median of the draws:

| Problem | Matérn, dense | Wendland, 50 per row | all | **all + knn** | farthest n/2 | farthest n/2 + knn | k-means++ n/2 | cover n/2 | k-means n/2 | random n/2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-D chirp with a jump | 0.042 | 0.13 | 0.070 | **0.046** | 0.072 | **0.044** | 0.069 | 0.071 | 0.072 | 0.076 |
| 2-D clusters | 0.051 | 0.65 | 0.58 | **0.18** | 0.54 | **0.19** | 0.56 | 0.55 | 0.56 | 0.61 |
| 3-D Ishigami | 0.074 | 0.38 | 0.31 | **0.29** | 0.32 | **0.29** | 0.31 | 0.32 | 0.33 | 0.38 |
| 6-D Hartmann | 0.21 | 0.82 | 0.52 | **0.51** | 0.60 | **0.51** | 0.59 | 0.53 | 0.61 | 0.57 |
| 10-D Friedman | 0.034 | 0.97 | 0.69 | **0.58** | 0.67 | 0.63 | 1.0 | 0.65 | 1.0 | 1.0 |
| Graph with walls | 0.14 | 0.28 | 0.12 | **0.099** | 0.11 | **0.098** | 0.11 | 0.11 | – | 0.12 |

All variants, over the five Euclidean problems. "Error ratio" is the geometric mean of error / smallest error of any variant on the same data; "coverage" the share of test points inside their 95% interval, on the worst problem; "time" one likelihood relative to "all" (2-D n = 20 000, 3-D n = 10 000, 6-D n = 5 000, sparse LU, one thread).

| Rule | error ratio | mean NLPD | worst coverage | time |
|---|---|---|---|---|
| all | 1.46 | 5.6 | 36% | 1 / 1 / 1 |
| **all + knn** | **1.02** | **0.23** | **90%** | 1.39 / 1.30 / 0.94 |
| farthest n/2 | 1.49 | 2.5 | 47% | 0.73 / 1.03 / 0.74 |
| farthest n/2 + knn | 1.06 | 0.34 | 89% | 0.94 / 0.99 / 0.82 |
| k-means++ n/2 | 1.70 | 7.1 | 50% | 0.88 / 1.29 / 1.03 |
| cover n/2 | 1.47 | 2.4 | 47% | 0.86 / 0.95 / 0.68 |
| k-means n/2 | 1.70 | 12 | 41% | 0.72 / 0.98 / 0.66 |
| random n/2 | 1.83 | 15 | 45% | 0.68 / 0.96 / 0.79 |
| farthest n/4 | 1.72 | 1.5 | 67% | 0.62 / 0.96 / 0.64 |
| farthest n/4 + knn | 1.46 | 2.2 | 90% | 0.76 / 1.19 / 0.88 |

- **The adapted radius matters more than the landmark rule.** Its gain is largest where the density varies (3 times less error on the 2-D clusters) and with n or n/2 landmarks no median got worse.
- **Fewer landmarks save little time and cost accuracy.** S and the factorization depend on the nonzeros per row, which are the same for all. The n/8 variants and the other n/4 ones have error ratios of 1.8 to 3.2.
- **If time comes first,** farthest n/2 + knn is 13 to 32% faster per likelihood than all + knn, for 4% more error. Its landmarks cost about two likelihoods to choose.
- **The number of neighbors hardly matters:** with 5, 10, 20 or 40 the errors differ by less than 20% on every problem (2 draws each); 10 has the best worst-case coverage.
- **Letting the data choose the rule does not pay.** Taking the variant with the highest marginal likelihood, or the best leave-one-out score, on each data set gives error ratios of 1.12 and 1.15 over all six problems, against 1.02 for always taking all + knn, and needs every variant trained.

## 4. Cost under gp2Scale

Two workers on a 4-core machine, sparse LU, about 50 nonzeros per row, one run each.

| Case | assemble S | one likelihood | LU fill | `tell()` of 100 points | variance at 500 points |
|---|---|---|---|---|---|
| all, 2-D, n = 20 000 | 0.4 s | 2.2 s | 12× | 2.8 s | 4.6 s |
| all, 3-D, n = 20 000 | 0.3 s | 13.6 s | 46× | 14.1 s | 10.7 s |
| all, 6-D, n = 5 000 | 0.4 s | 5.8 s | 52× | 4.9 s | 3.3 s |
| all, 2-D, n = 100 000 | 1.7 s | 25.6 s | 20× | 28.4 s | 33.5 s |
| **all + knn, 2-D, n = 100 000** | 3.8 s | 38.2 s | 23× | 39.8 s | 43.2 s |

The factorization dominates, not S and not U. A `tell()` costs about one likelihood, because sparse LU refactors everything even when the landmarks are fixed.

## 5. Not tested

- Accuracy above 1000 points, real data sets, a real cluster, a GPU, and training under gp2Scale with `mcmc`.
- A separate radius per input (`ard=True`) in this comparison. It should help where inputs do nothing, as in the 10-D problem.
- S with more than 50 nonzeros per row. That is the main lever left on accuracy, and costs time.
- Gradients for training are central differences of the likelihood, which is slow with many radii.
