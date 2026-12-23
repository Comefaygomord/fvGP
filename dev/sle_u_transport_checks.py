"""Measurements behind dev/sle_u_transport_design.md.

Written against fvGP at 60aaf12, before the feature existed: `prototype()` patches methods that
the implementation has since changed, so run it there.

    OMP_NUM_THREADS=2 python dev/sle_u_transport_checks.py [endtoend|solvers|compress|prior|append|gpcam]

Prototypes the recommended interface without touching the library: `prototype()` patches
GPkv and GPposterior at run time, only inside this process. The patches show where the real
change goes; they are not the proposed implementation. Runs next to sle_wp1_checks.py.
"""
import contextlib
import copy
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).parent))
from sle_wp1_checks import NOISE, R  # noqa: E402  (R: reference code of the plan's Appendix A)

from fvgp import GP  # noqa: E402
from fvgp import gp_lin_alg as la  # noqa: E402
from fvgp.gp_kv import GPkv  # noqa: E402
from fvgp.gp_posterior import GPposterior  # noqa: E402

NU = 1.5
THETA = np.array([1.3, 0.9, 1.0, 1.0])       # sig2, ell, a, beta; r is appended by problem()


class SLEKernel:
    """The recommended interface: one kernel object with three evaluations.

    x holds integer indices into the rows of `D`, the distances from every point (training
    and test) to the landmarks. `__call__` is all that gp2Scale's workers ever see.
    """

    def __init__(self, D, a_min=1.0, ell_max=4.0):
        self.D = sp.csr_matrix(D)
        self.omega, self.tau, _ = R.fit_far_field(NU, (a_min / ell_max) ** 2, tol=1e-10)

    def _embed(self, x, h):
        rows = self.D[np.asarray(x)[:, 0].astype(int)]
        b, _ = R.bump(rows.data, h[2], h[4], h[3])
        phi = sp.csr_matrix((b, rows.indices, rows.indptr), shape=rows.shape)
        return phi, np.asarray(phi.multiply(phi).sum(axis=1)).ravel()

    def __call__(self, x1, x2, h):
        """S on one block, sparse."""
        (p1, q1), (p2, q2) = self._embed(x1, h), self._embed(x2, h)
        G = (p1 @ p2.T).tocoo()
        wF = (q1[G.row] + q2[G.col]) / h[1] ** 2
        s = h[0] * (R.kappa1(wF - 2.0 * G.data / h[1] ** 2, NU) - R.kappa1(wF, NU))
        return sp.csr_matrix((s, (G.row, G.col)), shape=G.shape)

    def low_rank_factor(self, x, h):
        """u(x), one row per point: (len(x), Q)."""
        _, q = self._embed(x, h)
        return np.sqrt(h[0] * self.omega) * np.exp(-np.outer(q, self.tau) / h[1] ** 2)

    def full(self, x1, x2, h):
        """The exact, dense SLE kernel; for the small (n_pred x n_pred) prior block."""
        (p1, q1), (p2, q2) = self._embed(x1, h), self._embed(x2, h)
        w = (q1[:, None] + q2[None, :] - 2.0 * (p1 @ p2.T).toarray()) / h[1] ** 2
        return h[0] * R.kappa1(w, NU)


def problem(n, n_test=60, n_isolated=10, seed=0, neighbors=8):
    """n training points, then n_test test points, the last n_isolated outside every support."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 2))
    T = rng.uniform(size=(n_test, 2))
    T[n_test - n_isolated:] += 5.0
    r = float(np.sqrt(neighbors / (np.pi * n)))
    dist = cdist(np.vstack([X, T]), X)
    i, j = np.nonzero(dist < 1.3 * r)
    D = sp.csr_matrix((dist[i, j], (i, j)), shape=dist.shape)
    y = np.sin(6 * X[:, 0]) * np.cos(4 * X[:, 1]) + 0.1 * rng.standard_normal(n)
    index = np.arange(n + n_test, dtype=float)[:, None]
    return SLEKernel(D), index[:n], y, index[n:], np.append(THETA, r)


# ---- The algebra: A = S + V behind any solver, U U^T on top -----------------------------
def compress(U, floor):
    """U V_p, dropping the directions of U^T U with eigenvalue <= floor."""
    lam, V = np.linalg.eigh(U.T @ U)
    return U @ V[:, lam > floor]


class Woodbury:
    """C = A + U U^T, given P = A^-1 U."""

    def __init__(self, U, P):
        M = np.eye(U.shape[1]) + U.T @ P
        self.U, self.P, self.M = U, P, cho_factor(0.5 * (M + M.T), lower=True)

    def correct(self, X):
        """C^-1 b from X = A^-1 b."""
        return X - self.P @ cho_solve(self.M, self.U.T @ X)

    def logdet_M(self):
        return 2.0 * np.log(np.diag(self.M[0])).sum()


@contextlib.contextmanager
def prototype(compression=None):
    """Patch fvGP so that a kernel with `low_rank_factor` is used as S + U U^T.

    compression: None, or c to drop eigenvalues of U^T U below c * min(noise).
    """
    saved = {(c, f): getattr(c, f) for c, f in (
        (GPkv, "_refresh"), (GPkv, "solve"), (GPkv, "logdet"), (GPkv, "compute_new_KVlogdet_KVinvY"),
        (GPkv, "__getstate__"),
        (GPposterior, "posterior_mean"), (GPposterior, "_posterior_covariance"))}
    old = {f: v for (_, f), v in saved.items()}

    def factor_of(kv, h):
        U = kv.prior.kernel.low_rank_factor(kv.x_data, h)
        return U if compression is None else compress(U, compression * np.min(kv.V))

    def refresh(kv, rank_n_update):
        kv.woodbury = None
        old["_refresh"](kv, rank_n_update)                     # A alone: factor, A^-1(y-m), log|A|
        U = factor_of(kv, kv.prior.hyperparameters)
        w = Woodbury(U, old["solve"](kv, U))
        kv.KVinvY, kv.logdet_KV, kv.woodbury = w.correct(kv.KVinvY), kv.logdet_KV + w.logdet_M(), w

    def solve(kv, b, x0=None):
        X = old["solve"](kv, b, x0=x0)
        return X if kv.woodbury is None else kv.woodbury.correct(X)

    def compute_new(kv, K, V, m, x0=None):
        # every branch of the mode ladder solves for the columns of y_data: hand it [y-m, U]
        U, y = factor_of(kv, kv.trial), kv.data.y_data
        kv.data.y_data = np.hstack([y - kv.mean_columns(m), U])
        try:
            X, logdet = old["compute_new_KVlogdet_KVinvY"](kv, K, V, np.zeros(len(y)))
        finally:
            kv.data.y_data = y
        w = Woodbury(U, X[:, y.shape[1]:])
        return w.correct(X[:, :y.shape[1]]), logdet + w.logdet_M()

    def getstate(kv):                      # lists its fields by name: a new factor must be added
        return dict(old["__getstate__"](kv), woodbury=kv.woodbury)

    def posterior_mean(post, x_pred, hyperparameters=None, x_out=None):
        res, h, u = old["posterior_mean"](post, x_pred), post.hyperparameters, post.prior.kernel.low_rank_factor
        res["m(x)"] = res["m(x)"] + (u(x_pred, h) @ (u(post.x_data, h).T @ post.KVinvY)).ravel()
        return res

    def posterior_covariance(post, x_in, variance_only, add_noise):
        h, kernel = post.hyperparameters, post.prior.kernel
        k = post.cross_covariance(x_in, h)
        k = post._dense(k) + kernel.low_rank_factor(post.x_data, h) @ kernel.low_rank_factor(x_in, h).T
        S = kernel.full(x_in, x_in, h) - k.T @ post.KVsolve(k)
        return np.array(np.diag(S)), None if variance_only else S

    new = dict(_refresh=refresh, solve=solve, logdet=old["logdet"], __getstate__=getstate,
               compute_new_KVlogdet_KVinvY=compute_new, posterior_mean=posterior_mean,
               _posterior_covariance=posterior_covariance)
    try:
        for c, f in saved: setattr(c, f, new[f])
        yield
    finally:
        for (c, f), v in saved.items(): setattr(c, f, v)


def log_likelihood(gp, h):
    gp.kv.trial = h                       # the real change passes U next to K instead
    return gp.log_likelihood(h)


def reference(kernel, x, y, x_test, h):
    """Log likelihood, posterior mean and variance from the dense, exact SLE kernel."""
    C = kernel.full(x, x, h) + NOISE * np.eye(len(x))
    L = cho_factor(C, lower=True)
    a, k = cho_solve(L, y), kernel.full(x, x_test, h)
    ll = -0.5 * y @ a - np.log(np.diag(L[0])).sum() - 0.5 * len(y) * np.log(2 * np.pi)
    return ll, k.T @ a, h[0] - np.einsum("ij,ij->j", k, cho_solve(L, k))


def build(kernel, x, y, h, cls=GP, **kwargs):
    return cls(x, y, init_hyperparameters=h, noise_variances=np.full(len(x), NOISE), kernel_function=kernel,
               prior_mean_function=lambda a, b: np.zeros(len(a)), **kwargs)


OTHER = np.array([1.5, 0.7, 1.2, 0.8, 1.1])   # factors to a second hyperparameter vector


def report(label, gp, kernel, x, y, x_test, h):
    ll, mean, var = reference(kernel, x, y, x_test, h)
    ll2 = reference(kernel, x, y, x_test, h * OTHER)[0]
    m = gp.posterior_mean(x_test)["m(x)"]
    v = gp.posterior_covariance(x_test, variance_only=True)["v(x)"]
    print(f"{label:34s} logL {gp.log_likelihood() - ll:+.1e}  logL(other theta) "
          f"{log_likelihood(gp, h * OTHER) - ll2:+.1e}  mean {abs(m - mean).max():.0e}  var {abs(v - var).max():.0e}")


# ---- Checks ---------------------------------------------------------------------------
def check_endtoend():
    """Through real gp2Scale workers, sparseLU, against the dense exact kernel."""
    from distributed import Client, LocalCluster
    n = 2000
    kernel, x, y, x_test, h = problem(n)
    print(f"\n== end to end: gp2Scale, 2 workers, n={n}, Q={len(kernel.tau)}; errors against dense ==")
    with LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as cluster, \
            Client(cluster) as client:
        client.run(lambda p: sys.path.insert(0, p), str(Path(__file__).parent))
        with prototype():
            gp = build(kernel, x, y, h, gp2Scale=True, dask_client=client, gp2Scale_batch_size=300,
                       linalg_mode="sparseLU")
            report("sparseLU", gp, kernel, x, y, x_test, h)


def check_solvers():
    """The same algebra on top of the other solvers, no cluster. Errors against dense."""
    n = 2000
    kernel, x, y, x_test, h = problem(n)
    tight = {"sparse_minres_tol": 1e-10, "sparse_cg_tol": 1e-10}
    print(f"\n== solvers: n={n}; logL of the iterative ones carries the stochastic log-determinant ==")
    for mode, args in (("Chol", {}), ("sparseLU", {}), ("sparseMINRES", {}), ("sparseMINRES", tight),
                       ("sparseCG", tight)):
        with prototype():
            report(f"{mode}{' 1e-10' if args else ''}", build(kernel, x, y, h, linalg_mode=mode, args=dict(args)),
                   kernel, x, y, x_test, h)


def check_compress():
    """Where to cut U, what it costs in the likelihood and the prediction, and what block CG needs."""
    n = 2000
    kernel, x, y, x_test, h = problem(n)
    U = kernel.low_rank_factor(x, h)
    lam = np.linalg.eigvalsh(U.T @ U)[::-1]
    print(f"\n== compression: n={n}, Q={U.shape[1]}, largest eigenvalue of U^T U {lam[0]:.0f}, noise {NOISE} ==")
    A = (kernel(x, x, h) + NOISE * sp.identity(n)).tocsr()
    block = {"sparse_krylov_mode": "block", "sparse_cg_tol": 1e-10, "sparse_cg_maxiter": 500}
    ll, mean, var = reference(kernel, x, y, x_test, h)
    for c in (None, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        Uc = U if c is None else compress(U, c * NOISE)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            la.calculate_sparse_conj_grad(A, np.column_stack([y, Uc]), args=block)
        with prototype(compression=c):
            gp = build(kernel, x, y, h, linalg_mode="sparseLU")
            m = gp.posterior_mean(x_test)["m(x)"]
            v = gp.posterior_covariance(x_test, variance_only=True)["v(x)"]
        em, ev = abs(m - mean), abs(v - var)
        print(f"cut {'none' if c is None else f'{c:.0e} * noise':14s} p={Uc.shape[1]:2d}  logL "
              f"{gp.log_likelihood() - ll:+.0e}  near data: mean {em[:-10].max():.0e} var {ev[:-10].max():.0e}  "
              f"outside supports: mean {em[-10:].max():.0e} var {ev[-10:].max():.0e}  "
              f"block CG {'FAILS' if caught else 'converges'}")


def check_prior():
    """Why the prior block needs its own evaluation, and the cost of the kernel object on the wire."""
    kernel, x, y, x_test, h = problem(2000)
    u = kernel.low_rank_factor(x_test, h)
    wrong = kernel(x_test, x_test, h).toarray() + u @ u.T
    exact = kernel.full(x_test, x_test, h)
    error = abs(np.diag(wrong - exact))
    print(f"\n== prior block at test points: |s + u u^T - k|, diagonal: near data {error[:-10].max():.0e}, "
          f"outside supports {error[-10:].max():.0e}")
    print(f"pickled kernel object with its distances: {len(pickle.dumps(kernel)) / 1e6:.2f} MB "
          f"({len(pickle.dumps(kernel)) / 2060:.0f} bytes per point)")


def check_append():
    """All training points are landmarks: does an append leave the old block of K alone?"""
    n, n0 = 600, 580
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(n, 2))
    r = float(np.sqrt(8 / (np.pi * n)))
    h = np.append(THETA, r)
    dist = cdist(X, X)

    def csr(d):
        i, j = np.nonzero(d < 1.3 * r)
        return sp.csr_matrix((d[i, j], (i, j)), shape=d.shape)
    before, after = SLEKernel(csr(dist[:, :n0])), SLEKernel(csr(dist))
    x = np.arange(n, dtype=float)[:, None]
    old = x[:n0]
    change = abs(before.full(old, old, h) - after.full(old, old, h))
    print(f"\n== append: {n - n0} points added to {n0}, moderate density ==")
    print(f"old block of K when the new points become landmarks: max change {change.max():.2f} "
          f"(signal variance {h[0]}), rows touched {np.mean(change.max(axis=1) > 1e-8):.0%}")
    q = before._embed(x[n0:], h)[1]
    print(f"landmarks kept fixed instead: smallest q of a new point {q.min():.2e} (Lemma 1 assumes q >= a^2 = 1)")
    far = np.array([[0.0]])
    fixed = SLEKernel(sp.vstack([sp.csr_matrix((2, n0)), csr(dist[:1, :n0])]))
    u = fixed.low_rank_factor(np.array([[0.0], [1.0]]), h)
    print(f"two new points outside every support: u.u = {u[0] @ u[1]:.6f}, "
          f"exact covariance {fixed.full(far, far, h)[0, 0]:.6f}")


class DenseSLEKernel:
    """The same interface with S returned dense."""

    def __init__(self, kernel):
        self.low_rank_factor, self.full, self.sparse = kernel.low_rank_factor, kernel.full, kernel

    def __call__(self, x1, x2, h):
        return self.sparse(x1, x2, h).toarray()


def attempt(label, f):
    try:
        f()
        print(f"{label}: works")
    except Exception as e:
        print(f"{label}: {type(e).__name__}: {str(e)[:80]}")


def check_gpcam():
    """gpCAM's GPOptimizer with the kernel object: nothing in gpCAM is patched."""
    from gpcam import GPOptimizer
    kernel, x, y, x_test, h = problem(600)
    print("\n== gpCAM: unmodified GPOptimizer, patched fvGP ==")
    with prototype():
        gp = build(kernel, x, y, h, cls=GPOptimizer, linalg_mode="sparseLU")
        report("GPOptimizer", gp, kernel, x, y, x_test, h)
        var = reference(kernel, x, y, x_test, h)[2]
        picked = gp.ask([t for t in x_test[:50]], acquisition_function="variance")["x"]
        print(f"ask(variance) over 50 candidates picks the point of largest exact variance: "
              f"{int(np.ravel(picked)[0]) == 600 + int(np.argmax(var[:50]))}")
        # dense S and Chol: a greedy batch deep-copies the GP and appends to it, see below
        gp = build(DenseSLEKernel(kernel), x, y, h, cls=GPOptimizer)
        batch = np.ravel(gp.ask([t for t in x_test[:50]], acquisition_function="variance", n=2)["x"]).astype(int)
        first = 600 + int(np.argmax(var[:50]))
        x1 = np.vstack([x, [[float(first)]]])             # condition the exact GP on the first pick
        second = 600 + int(np.argmax(reference(kernel, x1, np.append(y, 0.0), x_test[:50], h)[2]))
        print(f"greedy ask(n=2) with fixed landmarks matches the exact greedy choice: {list(batch) == [first, second]}")
    gp = build(kernel, x, y, h, linalg_mode="sparseLU")
    ll = reference(kernel, x, y, x_test, h)[0]
    print(f"the same object in today's fvGP is accepted silently, U ignored: "
          f"logL off by {gp.log_likelihood() - ll:+.1f}")
    print("today's fvGP without gp2Scale, kernel returning sparse S, no U involved:")
    attempt("  deepcopy with sparseLU", lambda: copy.deepcopy(gp))
    attempt("  append", lambda: gp.update_gp_data(x_test[:1], np.zeros(1), noise_variances_new=np.full(1, NOISE)))


CHECKS = {"endtoend": check_endtoend, "solvers": check_solvers, "compress": check_compress, "prior": check_prior,
          "append": check_append, "gpcam": check_gpcam}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHECKS:
        start = time.perf_counter()
        CHECKS[name]()
        print(f"[{name}: {time.perf_counter() - start:.1f} s]")
