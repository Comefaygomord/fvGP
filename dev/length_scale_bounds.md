# Upper default bound of the length scales in many dimensions

2026-12-24, Kaggle CPU, one thread per GP. `GP(x, y).train()` with every default, but the upper bound of the length
scales at 10 or at 100 times the range of each input. Inputs uniform in the unit cube, 10% noise, three functions of
the first 6 inputs at most: smooth, with a frequency that grows (wavy), with a jump (step). 8 seeds each, so 24 pairs
per row. RMSE against the noise-free function on 2000 new points; the ratio is a geometric mean over the pairs, the
p-value is from Wilcoxon's signed-rank test.

| D | points | RMSE, 100 / 10 | p | 95% coverage, 10 | 100 |
|---|---|---|---|---|---|
| 8 | 40 | 0.999 | 0.88 | 0.856 | 0.856 |
| 8 | 300 | 0.978 | 2e-4 | 0.935 | 0.936 |
| 8 | 1000 | 0.931 | 7e-3 | 0.937 | 0.944 |
| 10 | 50 | 1.030 | 0.17 | 0.886 | 0.879 |
| 10 | 300 | 0.997 | 0.02 | 0.947 | 0.944 |
| 10 | 1000 | 0.885 | 2e-4 | 0.936 | 0.941 |
| 14 | 70 | 0.997 | 0.76 | 0.892 | 0.878 |
| 14 | 300 | 0.938 | 4e-7 | 0.954 | 0.944 |
| 14 | 1000 | 0.889 | 1e-3 | 0.943 | 0.942 |
| 20 | 100 | 1.054 | 0.83 | 0.941 | 0.921 |
| 20 | 300 | 0.974 | 8e-3 | 0.957 | 0.940 |
| 20 | 1000 | 0.876 | 2e-6 | 0.947 | 0.936 |
| 30 | 150 | 1.044 | 0.92 | 0.946 | 0.935 |
| 30 | 300 | 0.936 | 6e-3 | 0.965 | 0.943 |
| 30 | 1000 | 0.840 | 1e-7 | 0.951 | 0.935 |

- Training takes up to 1.8 times as long (5.6 s to 9.9 s at D = 20, 1000 points).
- In a first run in 2 and 6 dimensions the wider bound did not help (ratios between 0.98 and 1.08, 15 pairs each).
- The functions depend on 6 inputs at most. Where every input matters, less gain is to be expected; not measured.
- Not measured: between 5 and 10 points per dimension, where the rule of 10 points per dimension switches.

The log-normal prior on the length scales whose median grows with sqrt(D) (Hvarfner et al. 2024, the default of
BoTorch) was tried in the same setting, 1000 and 5 D points, D = 2, 6, 10, 20, 5 seeds: RMSE ratios between 0.97 and
1.10 against the present defaults, so no gain here. It was trained without the restarts on a subset of the data.
