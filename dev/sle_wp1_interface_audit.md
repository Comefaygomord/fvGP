# WP1: can gp2Scale carry the SLE split K = S + U Uᵀ?

*Interface note for WP1 of [sle_gp2scale_plan_rev2.md](sle_gp2scale_plan_rev2.md), December 22, 2026. Audited: fvGP at `60aaf12`, gpCAM at `94d2326`. No library code was changed.*

**Short answer.** Yes for the sparse part S: gp2Scale already distributes it correctly from a user kernel. Not yet for the far-field part U: no interface carries it, because it depends on the hyperparameters and only K + V reaches the solver. That is the one hook that must be added. The trace hook is only needed for gradient training, which gp2Scale does not do today.

"Measured" numbers come from [sle_wp1_checks.py](sle_wp1_checks.py); "from the code" means read, not run.

## 1. Verdicts

| Item (plan section) | Status | Evidence |
|---|---|---|
| User-supplied sparse blocks (5.9) | **Works** | Measured; `gp2Scale_covariance.py:136` |
| Block solve, Q+1 right-hand sides (5.7) | **Direct: works. Iterative: works, but costs about Q+1 solves, and block CG needs a compressed U** | Measured; `gp_lin_alg.py:211`, `:1324`, `:1504` |
| Log-determinant of A (5.7) | **Direct: exact. Iterative: noisy, and biased at the default settings** | Measured; `gp_lin_alg.py:224`, `:1403` |
| tr(A⁻¹ ∂S) (5.7) | **Missing.** The gradient raises under gp2Scale | Measured; `gp_marginal_likelihood.py:278` |
| Prescribed block schedule (5.9) | **Missing.** Every upper-triangle block is scheduled | Measured; `gp2Scale_covariance.py:384-386` |
| U as a function of the hyperparameters | **Missing, and required** | Measured; `gp_kv.py:757` |
| Prediction with S and U (5.8) | **Missing**, for the same reason | From the code; `gp_posterior.py:283-284`, `:324-325` |

## 2. Measurements

Setup: n uniform points in the unit square, Euclidean distance, about 8 landmarks in range per point (r shrinks with n), Matérn-3/2 inner kernel, σ² = 1.3, ℓ = 0.9, σₙ² = 0.01. A has 21 nonzeros per row. The far-field fit has Q = 35 terms, 8 after the plan's compression at 1e-10.

### 2.1 Distributed assembly of S (n = 6000, 2 workers, batch 300)

- The assembled matrix equals the reference S to 1e-14, block-wise and row-wise.
- The block kernel needs **neither overlap triplets nor a global q**: G_IJ = Φ_I Φ_Jᵀ uses only the embedding rows of blocks I and J, and q is a row sum. gp2Scale rebuilds K at every evaluation, so it does not need the fixed pattern either. Triplets remain useful for ∂S and to avoid the sparse product.
- A fixed pattern is possible: explicit zeros survive the assembly if the kernel returns a sparse block. A dense block loses them.
- Schedule: 210 blocks are scheduled. With points in random order all 210 contain nonzeros, so a schedule would save nothing. With points sorted in strips only 64 do. **A block schedule pays only after spatial reordering.** Row-wise took 0.25–0.27 s against 1.7–1.8 s block-wise.
- `args` is shipped with every covariance. An extra 50 MB in it raised one evaluation from 0.48 s to 1.80 s (n = 3000), and dask warned about the graph size. Neighbor distances should be scattered once, as `x_data` is (`gp_prior.py:402`).

### 2.2 Solve with several right-hand sides (one thread)

Time relative to one right-hand side, n = 20 000:

| Solver | 9 rhs (compressed U) | 36 rhs (raw U) | Largest relative residual |
|---|---|---|---|
| sparseLU (factorization 0.35 s, one solve 0.011 s) | 2.9× | 12× | 7e-16 |
| MINRES, default tolerance 1e-5 | 7.7× | 24× | 1e-3 |
| MINRES, 1e-10 | 7.5× | 30× | 1e-8 |
| CG, 1e-10 | 7.0× | 26× | 1e-10 |
| block CG, 1e-10 | 13× | breaks down | 9e-11 (compressed) |

- **Block CG breaks down on the raw U**: non-finite iterates, then the MINRES fallback. The likely cause is that U is numerically rank deficient (rank 15 of 35 at relative tolerance 1e-10, n = 3000). A random block of the same shape and the compressed U both converge. The compression that Section 3.3 calls optional is therefore a requirement for this block CG.
- Block CG did not beat column-by-column CG. The plan's question, "Q+1 right-hand sides at the cost of roughly one solve", has the answer **no** on the iterative path.
- The default MINRES tolerance left relative residuals of 1e-3. The 1e-8 acceptance criterion of WP4 needs the direct path or explicit tolerances.

### 2.3 Log-determinant (error against sparseLU, 5 runs each)

| Setting | n = 5000 | n = 20 000 |
|---|---|---|
| Exact value | −1156.9 | −4960.7 |
| SLQ, default (1% relative) | +4.9 ± 4.6 | +31.0 ± 21.6 |
| SLQ, absolute target 1 | +4.3 ± 2.2, 3.4 s | +25.3 ± 2.4, 20 s |
| SLQ, default, Lanczos degree 60 | +1.3 ± 6.4 | −15.0 ± 19.0 |

(mean ± standard deviation of one run)

- At n = 20 000, tightening the sampling target removes the scatter and leaves an offset of about +25. More probes do not reduce it, which points to the Lanczos degree (default 20). Degree 60 was too noisy here to confirm this. `log_likelihood_variance()` does not include such an offset.
- log det M adds no noise of its own beyond the error of P = A⁻¹U.
- sparseLU took 0.26 s in the same test. Its fill grew from 5.8 to 9.1 times nnz(A) between n = 5000 and 20 000, in 2-D. It should be the first target, with the iterative path for larger n.

### 2.4 Trace

gp2Scale trains only with `mcmc` or `bo` (`gp.py:1332`), both gradient-free, so **a first version does not need this hook**. For later: 64 fixed Rademacher probes reuse the existing block solve, with one solve shared by all hyperparameters. At n = 3000:

| θ | Exact | Estimate ± standard error |
|---|---|---|
| σ² | 2245.8 | 2246.4 ± 0.3 |
| ℓ | −2648.2 | −2653.5 ± 8.6 |
| a | 2383.4 | 2388.2 ± 7.7 |
| r | 16 730 | 16 393 ± 686 |
| β | −299.3 | −301.4 ± 4.1 |
| σₙ² | 8043.4 | 7965.8 ± 40.9 |

The radius r is the hard one, with a 4% standard error.

### 2.5 Why U needs a new interface

A 3-tuple `linalg_mode` (factor, solve, logdet) can already hold the Woodbury algebra. With U frozen at one θ, the likelihood matches the dense one (−851.351980 for both, n = 1000). At another θ it is wrong: −1156.276 against −1155.650. `factor(KV)` receives only the matrix, so it cannot rebuild U(θ).

## 3. Smallest set of hooks

1. **A far-field callable**, for example `far_field_function(x, hyperparameters, args) -> U` of shape (len(x), Q). It is separate from the kernel, so U never passes through the workers, and it also gives u* at prediction points.
2. **A factorization `SparsePlusLowRank`**, modeled on `LowRankPlusDiagonal` (`gp_lin_alg.py:522`), with diag(d) replaced by any existing sparse solver for A. It returns C⁻¹b and log det C, so `log_likelihood` needs no change. It should compress U itself.
3. **Prediction**: use k* = s* + U u* in the posterior. The prior block k(x*, x*) must come from the full SLE kernel, not from S + UUᵀ, because the fit is not valid near distance zero (Lemma 1).
4. **Optional, later**: a block schedule passed to `distributed_covariance`, scattered kernel data, and the trace estimator with a gp2Scale gradient.

**Where: fvGP rather than gpCAM.** WP4 places the Woodbury wrapper in gpCAM. gpCAM's `GPOptimizerBase` inherits from `fvgp.GP` (`gp_optimizer_base.py:15`), forwards the constructor arguments (`:124`), and re-exports the kernels. A mode added to fvGP reaches gpCAM as a `linalg_mode` string with no solver code there. The new callable would have to be added to gpCAM's explicit constructor signatures. gpCAM contains no other SLE work: only a documentation mention of `bump` and `sle_kernel`.

## 4. Two existing bugs, independent of SLE

Both also occur with fvGP's own `wendland_anisotropic_gp2Scale_cpu_sparse` under gp2Scale. Neither is fixed here.

- **`posterior_mean(x, hyperparameters=...)`** raises `AssertionError: K is sparse but V is a dense matrix`. `_new_KVinvY` expands the noise vector into a dense N × N matrix (`gp_posterior.py:49`).
- **`posterior_covariance(x, variance_only=True)`** raises `ValueError: Input must be 1- or 2-d.` when the kernel returns a sparse matrix, because `np.diag` is applied to it (`gp_posterior.py:328`). Most of gpCAM's acquisition functions make this call (e.g. `surrogate_model.py:297`), so they should fail for such kernels (from the code, not run in gpCAM). `variance_only=False` works.

## 5. Limits

- One machine with 4 cores, 2 local dask workers, n ≤ 20 000. Nothing was tested on a cluster or a GPU.
- Only 2-D uniform points with Euclidean distances. LU fill, sparsity and conditioning will differ for graph or Wasserstein distances.
- One hyperparameter setting, one random dataset per n, and unpreconditioned iterative solvers.
- Timings are single runs and vary between runs. The two solve sizes ran at the same time.

## 6. Questions for Marcus

1. Is anyone already working on this plan?
2. Is a separate far-field callable acceptable, or should the kernel return (S, U), as a Kronecker kernel returns its list of factors?
3. Is a first version without gradients (`mcmc`/`bo`, sparseLU) useful to you?
4. Which n and which distance matter first? This decides whether the direct path is enough.
5. Should the two bugs in Section 4 be reported or fixed separately?
