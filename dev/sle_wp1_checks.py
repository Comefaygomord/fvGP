"""Measurements behind dev/sle_wp1_interface_audit.md (WP1 of dev/sle_gp2scale_plan_rev2.md).

    OMP_NUM_THREADS=2 python dev/sle_wp1_checks.py [assembly|zeros|existing|solve|logdet|trace|custom]

Without an argument every check runs. The SLE reference code is not copied here: it is read
from Appendix A of the plan, so the audit always tests what the plan specifies.
"""
import re
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from fvgp import GP
from fvgp import gp_lin_alg as la
from fvgp.gp2Scale_covariance import assemble_triplets, block_triplets, ranges

PLAN = Path(__file__).with_name("sle_gp2scale_plan_rev2.md").read_text(encoding="utf-8")
R = types.ModuleType("sle_split_ref")
exec(re.search(r"## Appendix A.*?```python\n(.*?)```", PLAN, re.S).group(1), R.__dict__)

NOISE = 1e-2
HP = dict(sig2=1.3, ell=0.9, a=1.0, r=None, beta=1.0)


def problem(n, neighbors=8, nu=1.5, seed=0, spatial_order=False):
    """n uniform points in the unit square; r such that a ball holds ~`neighbors` points."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 2))
    if spatial_order:   # vertical strips, sorted within: enough to make blocks local
        cells = max(1, int(np.sqrt(n / 50)))
        x = x[np.lexsort((x[:, 1], (x[:, 0] * cells).astype(int)))]
    y = np.sin(6 * x[:, 0]) * np.cos(4 * x[:, 1]) + 0.1 * rng.standard_normal(n)
    hp = dict(HP, r=float(np.sqrt(neighbors / (np.pi * n))))
    D = distances(x, hp["r"] * 1.2)          # r_max = 1.2 r
    omega, tau, _ = R.fit_far_field(nu, hp["a"] ** 2 / 16.0, tol=1e-10)
    return x, y, hp, D, omega, tau


def distances(x, radius):
    """CSR of the pairs closer than `radius`, the (zero) diagonal stored explicitly."""
    pairs = cKDTree(x).query_pairs(radius, output_type="ndarray")
    d = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
    i = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(len(x))])
    j = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(len(x))])
    return sp.csr_matrix((np.concatenate([d, d, np.zeros(len(x))]), (i, j)), shape=(len(x),) * 2)


def sle_block(x1, x2, hps, args):
    """S on one block, as gp2Scale calls it: x holds integer indices, args the distances.

    G_IJ = Phi_I Phi_J^T needs only the rows I and J of the embedding, and q_I is a row sum,
    so no triplets and no global q have to reach the worker.
    """
    sig2, ell, r = hps[:3]
    D, nu = args["sle_distances"], args["sle_nu"]
    phi, q = [], []
    for x in (x1, x2):
        rows = D[x[:, 0].astype(int)]
        b, _ = R.bump(rows.data, 1.0, r, 1.0)
        phi.append(sp.csr_matrix((b, rows.indices, rows.indptr), shape=rows.shape))
        q.append(np.asarray(phi[-1].multiply(phi[-1]).sum(axis=1)).ravel())
    G = (phi[0] @ phi[1].T).tocoo()
    wF = (q[0][G.row] + q[1][G.col]) / ell ** 2
    s = sig2 * (R.kappa1(wF - 2.0 * G.data / ell ** 2, nu) - R.kappa1(wF, nu))
    return sp.csr_matrix((s, (G.row, G.col)), shape=G.shape)


def compress(U, tol=1e-10):
    lam, V = np.linalg.eigh(U.T @ U)
    return U @ V[:, lam > tol * lam[-1]]


def timed(f, *args, **kwargs):
    start = time.perf_counter()
    result = f(*args, **kwargs)
    return result, time.perf_counter() - start


def dense_log_ml(C, y):
    L = np.linalg.cholesky(C)
    z = np.linalg.solve(L, y)
    return -0.5 * z @ z - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)


##########################################################################
def probe(gp):
    """What a gp2Scale GP with a sparse-returning kernel refuses."""
    h, x = gp.hyperparameters, gp.x_data[:3]
    for label, f in (
            ("gradient", lambda: gp.neg_log_likelihood_gradient(h)),
            ("posterior_mean(hyperparameters=...)", lambda: gp.posterior_mean(x, hyperparameters=h)),
            ("posterior_covariance(variance_only=True)", lambda: gp.posterior_covariance(x, variance_only=True)),
            ("posterior_covariance(variance_only=False)", lambda: gp.posterior_covariance(x))):
        try:
            f()
            print(f"  {label}: works")
        except Exception as e:
            print(f"  {label}: {type(e).__name__}: {str(e)[:90]}")


def check_existing():
    """The same probe with fvGP's own sparse Wendland kernel, and the price of large args."""
    from distributed import Client, LocalCluster
    from fvgp.kernels import wendland_anisotropic_gp2Scale_cpu_sparse
    import gc
    n = 3000
    x, y, hp, D, _, _ = problem(n)
    print(f"\n== existing behavior: n={n} ==")
    with LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as cluster, \
            Client(cluster) as client:
        for megabytes in (0, 50):
            gp = GP(x, y, init_hyperparameters=np.array([1.0, 0.05, 0.05]),
                    noise_variances=np.full(n, NOISE),
                    kernel_function=wendland_anisotropic_gp2Scale_cpu_sparse,
                    gp2Scale=True, dask_client=client, gp2Scale_batch_size=300, linalg_mode="sparseLU")
            if not megabytes:
                probe(gp)
            del gp
            gc.collect()
            client.run(lambda: None)
            gp = GP(np.arange(n, dtype=float)[:, None], y,
                    init_hyperparameters=np.array([hp["sig2"], hp["ell"], hp["r"]]),
                    noise_variances=np.full(n, NOISE), kernel_function=sle_block,
                    gp2Scale=True, dask_client=client, gp2Scale_batch_size=300, linalg_mode="sparseLU",
                    args={"sle_distances": D, "sle_nu": 1.5, "payload": np.ones(megabytes * 2 ** 17)})
            times = [timed(gp.prior.compute_prior_covariance_matrix, gp.x_data, gp.hyperparameters)[1]
                     for _ in range(3)]
            print(f"  {megabytes} MB extra in args: covariance {np.median(times):.2f} s")
            del gp
            gc.collect()
            client.run(lambda: None)


def check_assembly():
    """User-supplied sparse blocks through dask, and how many scheduled blocks are empty."""
    from distributed import Client, LocalCluster
    import gc
    n, batch = 6000, 300
    print(f"\n== assembly: n={n}, batch={batch} ==")
    with LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as cluster, \
            Client(cluster) as client:
        for ordered in (False, True):
            x, y, hp, D, omega, tau = problem(n, spatial_order=ordered)
            S = R.assemble(R.SLEStructure(D), hp, 1.5, omega, tau)["S"]
            coo = S.tocoo()
            nonzero = coo.data != 0
            used = {(i, j) for i, j in zip(coo.row[nonzero] // batch, coo.col[nonzero] // batch) if i <= j}
            blocks = len(ranges(n, batch))
            print(f"spatially ordered={ordered}: blocks scheduled {blocks * (blocks + 1) // 2}, "
                  f"containing nonzeros {len(used)}")
            for distribution in ("blockwise", "rowwise"):
                gp = GP(np.arange(n, dtype=float)[:, None], y,
                        init_hyperparameters=np.array([hp["sig2"], hp["ell"], hp["r"]]),
                        noise_variances=np.full(n, NOISE), kernel_function=sle_block,
                        gp2Scale=True, dask_client=client, gp2Scale_batch_size=batch,
                        gp2Scale_distribution=distribution, linalg_mode="sparseLU",
                        args={"sle_distances": D, "sle_nu": 1.5})
                K, seconds = timed(gp.prior.compute_prior_covariance_matrix, gp.x_data, gp.hyperparameters)
                print(f"  {distribution}: max|K-S|={abs(K - S).max():.1e}  {seconds:.2f} s  "
                      f"nnz K={K.nnz}, S on the r_max pattern={S.nnz}")
                if not ordered and distribution == "blockwise":
                    probe(gp)
                del gp
                gc.collect()
                client.run(lambda: None)


def check_zeros():
    """Do explicit zeros (the inactive pairs of a fixed pattern) survive the host assembly?"""
    block = sp.csr_matrix((np.array([1.0, 0.0, 1.0]), ([0, 0, 1], [0, 1, 1])), shape=(2, 2))
    for label, k in (("sparse kernel", block), ("dense kernel", block.toarray())):
        part = block_triplets(((0, 2), (0, 2)), np.zeros((2, 1)), np.zeros((2, 1)), None,
                              lambda a, b, h: k, 3, None, True, np.int32)
        K = assemble_triplets([part], 2, 2, True, np.int32)
        print(f"{label}: {K.nnz} stored entries out of 4 (2 are explicit zeros)")


def check_solve(sizes=(5000, 20000)):
    """Is a solve with Q+1 right-hand sides about as cheap as one?"""
    for n in sizes:
        x, y, hp, D, omega, tau = problem(n)
        out = R.assemble(R.SLEStructure(D), hp, 1.5, omega, tau)
        A = (out["S"] + NOISE * sp.identity(n)).tocsr()
        A.eliminate_zeros()
        U, Uc = out["U"], compress(out["U"])
        print(f"\n== solve: n={n}, nnz/row={A.nnz / n:.0f}, Q={U.shape[1]}, compressed to {Uc.shape[1]} ==")
        LU, seconds = timed(la.calculate_sparse_LU_factor, A)
        print(f"sparseLU factorization {seconds:.2f} s, fill nnz(L+U)/nnz(A)={(LU.L.nnz + LU.U.nnz) / A.nnz:.1f}")
        B9 = np.random.default_rng(0).standard_normal((n, 9))
        _, loop = timed(lambda: [la._apply_linear_operator(A, B9) for _ in range(50)])
        _, direct = timed(lambda: [A @ B9 for _ in range(50)])
        print(f"A @ (n x 9): {loop / 50 * 1e3:.2f} ms as block CG does it, {direct / 50 * 1e3:.2f} ms as one product")
        tight = {"sparse_cg_tol": 1e-10, "sparse_minres_tol": 1e-10}
        # capped: on the rank-deficient raw U it would otherwise run all 5000 iterations on NaN
        block = {"sparse_krylov_mode": "block", "sparse_cg_maxiter": 500}
        solvers = {
            "sparseLU": lambda B: la.calculate_LU_solve(LU, B),
            "MINRES (default 1e-5)": lambda B: la.calculate_sparse_minres(A, B),
            "MINRES 1e-10": lambda B: la.calculate_sparse_minres(A, B, args=tight),
            "CG 1e-10": lambda B: la.calculate_sparse_conj_grad(A, B, args=tight),
            "block CG 1e-5": lambda B: la.calculate_sparse_conj_grad(A, B, args=block),
            "block CG 1e-10": lambda B: la.calculate_sparse_conj_grad(A, B, args={**tight, **block}),
        }
        for name, solve in solvers.items():
            _, one = timed(solve, y[:, None])
            for label, factor in (("raw", U), ("compressed", Uc)):
                B = np.column_stack([y, factor])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    X, many = timed(solve, B)
                residual = (np.linalg.norm(A @ X - B, axis=0) / np.linalg.norm(B, axis=0)).max()
                note = f"  WARNING: {str(caught[0].message)[:60]}" if caught else ""
                print(f"{name:22s} {label:10s} 1 rhs {one:6.3f} s, {B.shape[1]:2d} rhs {many:6.3f} s "
                      f"(x{many / one:5.1f})  max rel residual {residual:.0e}{note}")


def check_logdet():
    """Precision of the two log-determinants on A = S + noise."""
    for n in (5000, 20000):
        x, y, hp, D, omega, tau = problem(n)
        A = (R.assemble(R.SLEStructure(D), hp, 1.5, omega, tau)["S"] + NOISE * sp.identity(n)).tocsr()
        A.eliminate_zeros()
        LU, factor_seconds = timed(la.calculate_sparse_LU_factor, A)
        exact = la.calculate_LU_logdet(LU)
        print(f"\n== logdet: n={n} ==\nsparseLU {exact:.3f} ({factor_seconds:.2f} s with the factorization)")
        for label, args in (("default (rtol 1%)", {}), ("atol 1", {"random_logdet_error_atol": 1.0}),
                            ("default, Lanczos 60", {"random_logdet_lanczos_degree": 60})):
            runs = [timed(la.calculate_random_logdet, A, "cpu", args=args) for _ in range(5)]
            errors = np.array([value - exact for value, _ in runs])
            print(f"SLQ {label:20s} mean error {errors.mean():+8.2f}, std {errors.std(ddof=1):6.2f}, "
                  f"{np.mean([s for _, s in runs]):.2f} s")


def check_trace():
    """tr(A^-1 dS) from the existing solve plus Rademacher probes, against the exact value."""
    n = 3000
    x, y, hp, D, omega, tau = problem(n)
    out = R.assemble(R.SLEStructure(D), hp, 1.5, omega, tau, grad=True)
    A = (out["S"] + NOISE * sp.identity(n)).tocsr()
    LU = la.calculate_sparse_LU_factor(A)
    Z = np.random.default_rng(1).choice([-1.0, 1.0], size=(n, 64))
    AinvZ = la.calculate_LU_solve(LU, Z)          # one block solve, shared by every theta
    print(f"\n== trace: n={n}, 64 fixed probes ==")
    for name, dS in list(out["dS"].items()) + [("noise", sp.identity(n, format="csr"))]:
        exact = np.trace(la.calculate_LU_solve(LU, dS.toarray()))
        samples = np.einsum("ij,ij->j", AinvZ, dS @ Z)
        print(f"{name:6s} exact {exact:12.3f}  Hutchinson {samples.mean():12.3f} "
              f"+- {samples.std(ddof=1) / 8:.3f}")


def check_custom():
    """Woodbury injected as the documented 3-tuple linalg_mode: right at one theta, stale at the next."""
    n = 1000
    x, y, hp, D, omega, tau = problem(n)
    theta = np.array([hp["sig2"], hp["ell"], hp["r"]])
    other = theta * np.array([1.5, 0.7, 1.1])
    structure = R.SLEStructure(D)

    def split(t):
        return R.assemble(structure, dict(hp, sig2=t[0], ell=t[1], r=t[2]), 1.5, omega, tau)

    U = split(theta)["U"]                          # frozen: factor(KV) is not told theta

    def factor(KV):
        LU = la.calculate_sparse_LU_factor(sp.csr_matrix(KV))
        P = LU.solve(U)
        return LU, P, np.eye(U.shape[1]) + U.T @ P

    def solve(f, b):
        LU, P, M = f
        X = LU.solve(np.asarray(b, dtype=float))
        return X - P @ np.linalg.solve(M, U.T @ X)

    def logdet(f):
        return la.calculate_LU_logdet(f[0]) + np.linalg.slogdet(f[2])[1]

    gp = GP(np.arange(n, dtype=float)[:, None], y, init_hyperparameters=theta,
            noise_variances=np.full(n, NOISE),
            kernel_function=lambda a, b, h, args: sle_block(a, b, h, args).toarray(),
            prior_mean_function=lambda a, h: np.zeros(len(a)),
            linalg_mode=(factor, solve, logdet), args={"sle_distances": D, "sle_nu": 1.5})
    print(f"\n== custom 3-tuple: n={n} ==")
    for label, t in (("theta of the frozen U", theta), ("another theta", other)):
        parts = split(t)
        C = parts["S"].toarray() + parts["U"] @ parts["U"].T + NOISE * np.eye(n)
        print(f"{label:22s} fvGP {gp.log_likelihood(t):.6f}   dense {dense_log_ml(C, y):.6f}")


CHECKS = {"assembly": check_assembly, "zeros": check_zeros, "existing": check_existing, "solve": check_solve, "logdet": check_logdet,
          "trace": check_trace, "custom": check_custom}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHECKS:
        CHECKS[name]()
