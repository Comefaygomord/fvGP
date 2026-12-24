# Carrying U through gp2Scale: design note for K = S + U Uᵀ

*For discussion with Marcus, December 23, 2026. Follows the [WP1 audit](sle_wp1_interface_audit.md). Code read: fvGP `60aaf12`, gpCAM `94d2326`. No library code was changed.*

> **Update, December 23:** option C is implemented; see [sle_landmarks.md](sle_landmarks.md). The rebuild that Section 5 worries about costs about one likelihood evaluation, and the fit now holds down to zero.

**Proposal.** Let the kernel be an object that returns S when called, as today, and has two extra methods: one for U, one for the exact kernel at prediction points. fvGP detects them and adds the Woodbury terms around whichever solver is already selected. gpCAM needs no new argument.

A prototype of this, patched in at run time, matches dense computations to 3e-10 in the log likelihood and 5e-11 in the posterior mean, through real gp2Scale workers (n = 2000, sparseLU).

**The decision that matters most is not the interface.** If every training point is a landmark, adding data changes the old entries of K, so `tell()` cannot append. See Section 5.

Each statement is marked **[V]** verified by running it, **[C]** read in the code, or **[A]** assumed. Numbers come from [sle_u_transport_checks.py](sle_u_transport_checks.py) unless the audit is named.

## 1. What has to change, whatever the interface

S already works: gp2Scale assembles it from a user kernel [V, audit]. Three things are missing.

1. **U(θ) must reach the solver.** U changes with every hyperparameter vector, but the solver only receives K + V [V, audit].
2. **Prediction needs k\* = s\* + U u\*.** Today the posterior would use s\* alone [C, `gp_posterior.py:274`, `:322`].
3. **The prior block k(x\*, x\*) must be the exact kernel.** It cannot be s + u uᵀ, because the exponential fit is not valid near zero. Using it gives a prior variance wrong by 4e-4 at σ² = 1.3 [V].

## 2. Three interfaces

| | A. Separate argument | B. Kernel returns (S, U) | C. Kernel object with methods |
|---|---|---|---|
| User writes | `GP(..., low_rank_function=u, prior_kernel_function=k)` | `kernel(x1, x2, hps) -> (S, U)` | `kernel(x1, x2, hps) -> S`, plus `kernel.low_rank_factor(x, hps) -> U` and `kernel.full(x1, x2, hps)` |
| Precedent in fvGP | mean and noise functions | the factor list of Kronecker mode | `CoregionalizationKernel`, whose `chain_rule` is found with `hasattr` (`gp_prior.py:285`) |
| gp2Scale workers | unchanged | `block_to_coo` must learn tuples; U is recomputed in every block and discarded | unchanged |
| gpCAM | two arguments through three constructors, `_initializeGP` and pickling | none | none |
| Main risk | S, U and k can come from inconsistent functions | U passes through workers for nothing | an fvGP without the feature ignores U silently |

A fourth route, extending the 3-tuple `linalg_mode` so that `factor` also receives the hyperparameters, is the smallest change. It leaves Woodbury to the user and does not solve prediction, so I would not take it.

**Recommendation: C.** S, U and k share the same embedding and the same fit, so they belong in one object. The audit suggested A. C keeps its main point, that U never passes through the workers, and avoids the gpCAM changes. A and C need the same internals, so moving from one to the other later is cheap.

The silent failure is real: today's fvGP accepts the object and ignores U, with the log likelihood off by only 1.6 at n = 600 [V]. gpCAM must therefore raise its `fvgp` version floor in the same release.

## 3. The linear algebra

With A = S + V and P = A⁻¹U:

- M = I + UᵀP
- C⁻¹b = A⁻¹b − P M⁻¹ Uᵀ A⁻¹b
- log det C = log det A + log det M

**Put it around the solver, not in a new solver.** Every branch of `GPkv` solves for the columns of y − m. If it is given the columns [y − m, U] instead, one pass yields A⁻¹(y − m) and P, and the correction follows. The prototype does this without touching any branch:

| Solver, n = 2000 | log likelihood | posterior mean | posterior variance |
|---|---|---|---|
| dense Cholesky | 3e-10 | 5e-11 | 3e-12 |
| sparseLU | 3e-10 | 5e-11 | 3e-12 |
| MINRES, default tolerance | noisy | 2e-3 | 1e-4 |
| MINRES, 1e-10 | noisy | 2e-8 | 3e-10 |
| CG, 1e-10 | noisy | 1e-10 | 1e-11 |

(largest error against the dense exact kernel; [V]; "noisy" is the stochastic log det A, off by up to 2.7 in the runs made)

- **Use sparseLU first, and ask for it explicitly.** The automatic choice takes sparseLU only below 50 001 points and a density of 1e-4 (`gp_kv.py:204`). At the audit's 21 nonzeros per row that needs more than 210 000 points, so it is never chosen [C].
- **Warm starts need care.** A one-column guess is repeated for every right-hand side (`gp_lin_alg.py:1284`), so the previous solution for y would also be used to start the columns of U [C]. Cache P as well, or start U cold.
- **Gradients stay out of scope.** gp2Scale trains with `mcmc` or `bo` only [C].

### Compressing U

U has Q = 35 columns but far fewer independent directions. Compression replaces U by U Vₚ, where Vₚ holds the leading eigenvectors of UᵀU.

- **Only block CG needs it.** Block CG fails on the raw U and converges after every cut tried [V]. LU, MINRES and column-by-column CG accept the raw U, but compression reduces their work.
- **Cut relative to the noise, not to the largest eigenvalue.** The largest eigenvalue grows with n, while the error is controlled by the noise. Dropping eigenvalues below c·min(σₙ²) changes log det C by at most Q·c.

| Cut | columns kept | log likelihood error | mean error | variance error |
|---|---|---|---|---|
| none | 35 | 3e-10 | 5e-11 | 3e-12 |
| c = 1e-8 | 9 | 3e-10 | 5e-11 | 3e-12 |
| c = 1e-6 | 8 | 1e-9 | 8e-11 | 1e-11 |
| c = 1e-4 | 6 | 3e-7 | 5e-9 | 5e-9 |

[V], n = 2000. I propose c = 1e-8 as the default. fvGP should compress, so that users cannot forget it. In the prototype only the solver uses the compressed U; prediction uses the full U and u\*, so Vₚ need not be stored.

## 4. Prediction, and the changes by file

- **Mean:** s\*ᵀγ + u\*ᵀ(Uᵀγ), with γ = C⁻¹(y − m), which fvGP already stores as `KVinvY`. s\* stays sparse.
- **Variance:** k(x\*, x\*) − k\*ᵀC⁻¹k\*, with k\* = s\* + U u\* formed in the column chunks that already exist.

| File | Change |
|---|---|
| `gp_prior.py` | Detect `low_rank_factor`. Compute U on the client in `_compute_prior` and `_update_prior`, and store it next to K. Use `kernel.full` for prediction–prediction blocks; `compute_covariances` serves both roles today. Add U to `__getstate__`. |
| `gp_lin_alg.py` | New `SparsePlusLowRank` (compression, M, correction, log det M), modeled on `LowRankPlusDiagonal` (`:522`). |
| `gp_kv.py` | Add the U columns and the correction in `_refresh`, `compute_new_KVinvY`, `compute_new_KVlogdet_KVinvY`, `solve` and `logdet`. Pass `U=` beside the existing `K=` and `V=`. Add the new factor to `__getstate__`, which lists its fields by name. |
| `gp_marginal_likelihood.py` | Pass U in `log_likelihood` and both `compute_new_*`. The likelihood formula itself is unchanged. |
| `gp_posterior.py` | `posterior_mean`, `_posterior_covariance`, `_prior_at`, `_new_KVinvY`. Reject, or extend, the gradient, joint-prior, entropy, mutual-information and total-correlation methods: they would silently use S alone. |
| `gp.py` | Documentation and validation. `GP.K` would return S, which must be stated. |
| `gp2Scale_covariance.py` | None. |

### gpCAM

- `GPOptimizer` with the kernel object ran unmodified on the patched fvGP. It matched the dense posterior, and `ask()` chose the same points as the exact kernel, for one point and for a greedy pair [V, without gp2Scale].
- gpCAM's code changes are the version floor and documentation [C]. The plan's WP4 places the Woodbury wrapper in gpCAM; I would put it in fvGP.
- Points are indices, so `ask()` needs a candidate list, not bounds [A].
- Under gp2Scale, greedy batches already raise an error, for any kernel [C, `surrogate_model.py:788`].

## 5. The landmark problem

The plan makes every training point a landmark. The embedding of an old point then changes when a point is added. Adding 20 points to 580 changed old entries of K by up to 0.27 (σ² = 1.3), and every row was affected [V]. fvGP's append keeps the old block (`gp_prior.py:359`), so it would be wrong without any warning.

| Choice | Consequence |
|---|---|
| Landmarks fixed at the start | Append is valid and `ask`/`tell` works as today. New points may lie far from every landmark, where Lemma 1 (q ≥ a²) fails: q fell to 0.46 for a² = 1 [V]. The fit must then hold down to zero, which needs more columns. |
| Every point a landmark | Faithful to the plan. Every `tell()` must rebuild S and U. |

I propose fixed landmarks for a first version, with a new landmark set as an explicit rebuild. This is a modeling choice, so it is yours.

## 6. Existing problems this work meets

None of them involves U.

1. The two bugs in Section 4 of the audit are now fixed on the fork's main branch ([PR 1](https://github.com/Comefaygomord/fvGP/pull/1)), but not in the fvGP version read here nor in the PyPI release 4.11.1. The end-to-end and gpCAM checks give the same results on that master [V].
2. A GP with sparseLU cannot be deep-copied or pickled: `cannot pickle 'SuperLU' object` [V]. gpCAM's greedy batches make such a copy.
3. Without gp2Scale, a kernel that returns a sparse matrix cannot append data: `ValueError` [V].

## 7. Not verified

- **Scale.** Everything ran at n ≤ 2000 on one machine, with 2-D points, Euclidean distances, Matérn 3/2 and one dataset per size. No cluster and no GPU.
- **Memory.** At n = 10⁶, U and P would take about 0.3 GB each on the client. Computed, not measured.
- **Shipping the kernel object.** It carries the distances, 173 bytes per point here [V], so about 170 MB at n = 10⁶ if that rate holds. The audit found that 50 MB in `args` slowed one evaluation from 0.48 s to 1.80 s. I assume the object costs the same, since both travel with every covariance call, and that scattering it once fixes it.
- **Block CG with compressed U** at large n or with ill-conditioned S.
- **Several outputs, append under gp2Scale, warm starts and preconditioners** with U.

## 8. Questions for Marcus

1. **Landmarks:** fixed for a run, or every training point? If every point, is a full rebuild at each `tell()` acceptable?
2. **Interface:** is a kernel object with optional methods acceptable, or do you prefer separate arguments (A)?
3. **Place:** do you agree that Woodbury belongs in fvGP rather than in gpCAM?
4. **First version:** are sparseLU, `mcmc`/`bo` and no gradients enough to be useful? Which n and which distance come first?
5. **Compression:** is the noise-relative cut acceptable, on by default?
6. **Unsupported methods:** should joint prior, entropy and total correlation raise an error in the first version?
