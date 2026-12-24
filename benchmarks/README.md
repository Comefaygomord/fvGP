# The benchmark

One command compares **your versions** of fvGP and gpCAM with each other and with the open source alternatives,
from 1 to 50 dimensions and from 50 to a million points. It writes one line per trial to `results/results.jsonl`
and a page to look at, `results/report.html` (in French).

## Use

Python 3.10 to 3.14, from this folder. On Windows use `py -3.13` for the first commands.

```bash
python bench.py env main                                   # this checkout, and ../gpCAM beside it (else PyPI)
python bench.py env competitors --competitors              # the other libraries, about 2 to 5 GB
python bench.py run --profile quick
```

Another version is another environment. `--fvgp` and `--gpcam` take a folder, a branch, a commit, `pypi` or
`pypi==4.11.1`:

```bash
python bench.py env released --fvgp pypi --gpcam pypi
python bench.py env idea --fvgp my-branch
python bench.py run --envs main idea                       # only what is not measured yet
python bench.py report --baseline main                     # versions are compared with this one
```

`main` is an editable install: change the code, run again, and the trials it affects are run again, because each
line records the commit and a mark of the local changes. A run can be stopped at any time and goes on where it was.

| profile | regression | loops | limit | time, one version and the competitors |
|---|---|---|---|---|
| `quick` | 8 problems, n = 200 and 1000, 2 seeds; 3 with 5000 | 2 optimizations, 1 mapping | 60 s | about an hour (4 cores) |
| `standard` | 22 problems, n = 200 to 100 000, 2 seeds, 3 noise levels | 6 optimizations, 5 mappings | 300 s | a night or more |
| `full` | 30 problems, n = 50 to 1 000 000, 5 seeds | 6 optimizations with 20 seeds | 1800 s | days |

`--suites`, `--problems`, `--n`, `--noise`, `--seeds`, `--methods` and `--timeout` cut out any part, and
`--dry-run` counts the trials first:

```bash
python bench.py run --suites regression --problems mix5 mix20 --n 1000 5000 --methods fvgp gpboost_vecchia
```

## What is tested

**Regression** (`rmse`, `nlpd`, `crps`, `cover95`, training and prediction time, memory). The functions are in
`problems.py`: smooth ones (`franke`, `borehole`), scales that change over the domain (`chirp`, `wavy`), jumps
(`phases`), narrow wells (`hartmann6`), useless inputs (`friedman`), and two families for any dimension:
`field5` is a draw from a Matern-3/2 Gaussian process in 5-D, `mix5` has waves, products and an oblique kink that no
GP here models exactly. These data sets are real: `terrain` (138 632 elevations, 2-D), `diabetes` (442 x 10), `airfoil` (1503 x 5),
`concrete` (1030 x 8), `wine` (1599 x 11), `powerplant` (9568 x 4) and `california` (20 433 x 8). The last five are
downloaded from Kaggle at their first use, and left out with a message if that fails. Six more come from Hugging Face,
from a benchmark whose authors found trees to be the best models for tables: `elevators`, `pol`, `ailerons`, `miami`,
`diamonds` and `house16`. For more real data, put `data/NAME.npz` with the arrays `x` (V, D) and `y` (V): `NAME` is then a problem for `--problems`.

**Optimization**: find the maximum in few noisy measurements. The score is the regret: 0 at the maximum, 1 for an
average random point.

**Mapping**: choose points to know the whole surface. The same scikit-learn GP is then fitted to the points of every
method, so only the choice of the points counts.

The models are in `methods.py`; a new one is one decorated function.

## Rules that keep it fair

- Two tracks that are never ranked together: `default` (what you get without choosing anything) and `matched`
  (Matern-3/2, one length scale per input, learned noise, the same start, one optimizer run). In `matched`, equal
  errors are expected and time is what differs.
- Same data, same starting points and same noise for every method. Inputs in the unit cube, outputs with variance 1.
- One trial at a time, each in a new process, with the same number of threads. Importing a library is not timed.
- A trial beyond the time or memory limit is stopped and recorded; larger sizes of the same problem are then recorded
  as `skipped`. Failures count as an infinite error in the rankings.
- `sle`, `grid` and `svgp` start at 2000 points: they are approximations for many points.

## Limits

- Few seeds in `quick`: it finds a broken or slow version, not a difference of a few percent.
- Times hold for one machine. The report uses the last machine and the last code of each environment.
- No GPU, no several outputs, no non-Euclidean inputs, and no gp2Scale on a cluster yet.
- The default settings of the competitors are ours to choose where a library has none (`svgp`).

## The result lines

For a program that learns which model suits which data, every line holds: `suite`, `problem`, `D`, `n`, `noise`, `seed`
(these give the same data again with `problems.draw`), `method`, `track`, `env`, `code`, `versions`, `machine`,
`machine_text`, `threads`, `timeout_s`, `memory_limit_gb`, `busy_before` (CPU load just before, in %), `time`, `status`
(`ok`, `timeout`, `memory`, `error`, `unsupported`, `skipped`), `error`, `warnings`, `train_s`, `predict_s`, `mem_gb`,
and the scores.
