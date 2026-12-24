"""The SLE kernel split K = S + U U^T, against dense computations with the same kernel."""
import copy
import pickle

import numpy as np
import pytest
from distributed.utils_test import client, loop, cluster_fixture, loop_in_thread, cleanup  # noqa: F401
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

from fvgp import GP
from fvgp import gp_lin_alg as la
from fvgp import sle
from fvgp.sle import SLEKernel

NOISE = 0.01
EXACT = {"sparse_minres_tol": 1e-12, "sparse_cg_tol": 1e-12}


def _problem(dim, n=120, seed=0, ard=False, nu=1.5, landmarks="farthest", outputs=1):
    """Data in [0, 1]^dim, 9 prediction points of which 2 lie outside every support, a kernel, hyperparameters."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, dim))
    y = np.column_stack([np.sin((k + 4) * x[:, 0]) + x.sum(1) ** 2 / dim for k in range(outputs)])
    x_pred = np.vstack([rng.uniform(size=(5, dim)), x[:2], x[:2] + 7.0])
    if landmarks == "farthest": landmarks = sle.farthest_point_landmarks(x, n // 3)
    kernel = SLEKernel(landmarks, spacing=0.3 if isinstance(landmarks, str) and landmarks == "cover" else None,
                       nu=nu, ard=ard)
    # a radius that leaves S sparse but reaches the nearest landmarks in every dimension
    nearest = np.sort(sle._distances(x, x), axis=1)[:, 5]
    radius = 1.1 * np.max(nearest)
    h = np.r_[1.3, 0.8, 1.2, radius * np.linspace(1.0, 1.4, dim) if ard else radius]
    return x, y, x_pred, kernel, h


def _pair(x, y, kernel, h, **kwargs):
    """The GP with the split kernel, and the dense GP with the same covariance."""
    noise = np.full(len(x), NOISE)
    return (GP(x, y, h, noise, kernel_function=kernel, **kwargs),
            GP(x, y, h, noise, kernel_function=kernel.for_data(x).full))


def _assert_same(gp, reference, x_pred, h, atol=1e-7):
    other = h * np.linspace(0.8, 1.2, len(h))
    assert np.isclose(gp.log_likelihood(), reference.log_likelihood(), rtol=0, atol=atol)
    assert np.isclose(gp.log_likelihood(other), reference.log_likelihood(other), rtol=0, atol=atol)
    for hps in (None, other):
        assert np.allclose(gp.posterior_mean(x_pred, hyperparameters=hps)["m(x)"],
                           reference.posterior_mean(x_pred, hyperparameters=hps)["m(x)"], rtol=0, atol=atol)
    expected = reference.posterior_covariance(x_pred)
    full = gp.posterior_covariance(x_pred)
    assert np.allclose(full["S"], expected["S"], rtol=0, atol=atol)
    assert np.allclose(full["v(x)"], expected["v(x)"], rtol=0, atol=atol)
    assert np.allclose(gp.posterior_covariance(x_pred, variance_only=True)["v(x)"], expected["v(x)"], rtol=0, atol=atol)


# ---- the kernel ----------------------------------------------------------------------
@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5, np.inf])
def test_exponential_mixture_is_the_matern_kernel_from_zero_to_infinity(nu):
    w = np.r_[0.0, np.geomspace(1e-14, 1e7, 5000)]
    omega, tau = sle.exponential_mixture(nu)
    assert np.all(omega > 0) and np.all(tau > 0)
    assert np.max(np.abs(np.exp(-np.outer(w, tau)) @ omega - sle._kappa(w, nu))) < 1e-10


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5, np.inf])
@pytest.mark.parametrize("dim", [1, 2, 3, 6, 10])
def test_split_is_the_kernel_and_both_parts_are_psd(dim, nu):
    x, _, x_pred, kernel, h = _problem(dim, nu=nu)
    S, U, K = kernel(x, x, h).toarray(), kernel.low_rank_factor(x, h), kernel.full(x, x, h)
    assert np.allclose(S + U @ U.T, K, rtol=0, atol=1e-9)
    assert np.allclose(kernel(x_pred, x, h).toarray() + kernel.low_rank_factor(x_pred, h) @ U.T,
                       kernel.full(x_pred, x, h), rtol=0, atol=1e-9)
    assert np.linalg.eigvalsh(S)[0] > -1e-9 and np.linalg.eigvalsh(K)[0] > -1e-9
    assert np.allclose(np.diag(K), h[0], rtol=0, atol=1e-14)
    phi = kernel._embed(x, h)[0].toarray()          # exactly zero without a shared landmark
    assert not np.any(S[(phi @ phi.T) == 0.0])
    # outside every support all embeddings are zero: the points are perfectly correlated
    assert np.allclose(kernel.full(x_pred[-2:], x_pred[-2:], h), h[0], rtol=0, atol=1e-14)


def test_it_replaces_the_deprecated_sle_kernel():
    """The conversion that the deprecation warning of fvgp.kernels.sle_kernel gives."""
    from fvgp.kernels import sle_kernel
    x, _, x_pred, _, _ = _problem(2)
    amplitude, radius, beta, length_scale = 1.3, 0.4, 1.2, 1.28
    with pytest.warns(FutureWarning, match="fvgp.sle.SLEKernel"):
        old = sle_kernel(x_pred, x, np.array([amplitude, radius, beta, length_scale]), {"x_data": x})
    new = SLEKernel(x, nu=np.inf).full(x_pred, x, np.array([amplitude, np.sqrt(length_scale / 2), beta, radius]))
    assert np.allclose(new, old)


def test_ard_scales_each_input():
    x, _, _, kernel, h = _problem(3, ard=True)
    scale = h[3:]
    iso = SLEKernel(kernel.landmarks / scale)
    assert np.allclose(kernel.full(x, x, h), iso.full(x / scale, x / scale, np.r_[h[:3], 1.0]))


def test_wrong_arguments():
    for kwargs in (dict(landmarks="most"), dict(landmarks="cover"), dict(landmarks="all", spacing=1.0),
                   dict(landmarks="all", nu=2.0), dict(landmarks="all", ard=True, distance=lambda a, b: 0)):
        with pytest.raises(ValueError): SLEKernel(**kwargs)
    with pytest.raises(ValueError, match="chosen from the data"):
        SLEKernel("all")(np.zeros((2, 1)), np.zeros((2, 1)), np.ones(4))


# ---- the GP --------------------------------------------------------------------------
@pytest.mark.parametrize("dim, ard, nu", [(1, False, 1.5), (2, True, 0.5), (3, False, 2.5), (6, True, 1.5),
                                          (10, False, np.inf)])
@pytest.mark.parametrize("mode", [None, "CholInv", "Inv", "sparseLU"])
def test_gp_matches_dense(dim, ard, nu, mode):
    x, y, x_pred, kernel, h = _problem(dim, ard=ard, nu=nu)
    gp, reference = _pair(x, y, kernel, h, linalg_mode=mode)
    assert sparse.issparse(gp.K)
    _assert_same(gp, reference, x_pred, h)
    copy = pickle.loads(pickle.dumps(gp)) if mode != "sparseLU" else gp      # SuperLU does not pickle
    assert np.array_equal(copy.posterior_mean(x_pred)["m(x)"], gp.posterior_mean(x_pred)["m(x)"])
    # the methods that build a joint covariance use all of K, not S alone
    for method in ("gp_mutual_information", "gp_total_correlation", "gp_relative_information_entropy"):
        ours, theirs = (list(getattr(g, method)(x_pred[:5]).values())[-1] for g in (gp, reference))
        assert np.isclose(ours, theirs, rtol=1e-5)
    for method in ("posterior_mean_grad", "posterior_covariance_grad"):
        ours, theirs = (list(getattr(g, method)(x_pred[:3]).values())[3] for g in (gp, reference))
        assert np.allclose(ours, theirs, atol=1e-5)


@pytest.mark.parametrize("args", [EXACT, dict(EXACT, sparse_krylov_mode="block")])
@pytest.mark.parametrize("mode", ["sparseMINRES", "sparseCG", "sparseCGpre_block_jacobi", "sparseSolve"])
def test_iterative_modes_solve_the_split_system(mode, args):
    x, y, x_pred, kernel, h = _problem(3)
    gp, reference = _pair(x, y, kernel, h, linalg_mode=mode, args=dict(args, sparse_krylov_warm_start=True))
    assert np.allclose(gp.posterior_mean(x_pred)["m(x)"], reference.posterior_mean(x_pred)["m(x)"], atol=1e-7)
    assert np.allclose(gp.posterior_covariance(x_pred)["S"], reference.posterior_covariance(x_pred)["S"], atol=1e-7)
    noise = 6 * np.sqrt(gp.marginal_likelihood.log_likelihood_variance())   # the stochastic log|S + V|
    assert abs(gp.log_likelihood() - reference.log_likelihood()) < noise + 0.5
    with pytest.raises(NotImplementedError, match="exact log-determinant"): gp.neg_log_likelihood_gradient(h)


@pytest.mark.parametrize("dim", [2, 6])
def test_several_outputs(dim):
    x, y, x_pred, kernel, h = _problem(dim, outputs=3)
    gp, reference = _pair(x, y, kernel, h)
    _assert_same(gp, reference, x_pred, h)


@pytest.mark.parametrize("landmarks", ["farthest", "all", "cover"])
@pytest.mark.parametrize("mode", [None, "sparseLU"])
def test_append_and_overwrite_match_a_new_gp(landmarks, mode):
    """Also where the new points become landmarks, which changes K between the old points."""
    x, y, x_pred, kernel, h = _problem(2, landmarks=landmarks)
    gp, _ = _pair(x[:100], y[:100], kernel, h, linalg_mode=mode)
    before = gp.K[:100, :100].toarray()      # new cover landmarks are far from the old points here
    new_x, new_y = np.vstack([x[100:], x[:3] + 2.0]), np.vstack([y[100:], y[:3]])
    gp.update_gp_data(new_x, new_y, noise_variances_new=np.full(23, NOISE))
    _, reference = _pair(np.vstack([x[:100], new_x]), np.vstack([y[:100], new_y]), kernel, h)
    _assert_same(gp, reference, x_pred, h)
    assert np.allclose(before, gp.K[:100, :100].toarray(), atol=1e-12) == (landmarks != "all")
    gp.update_gp_data(x[:50], y[:50], noise_variances_new=np.full(50, NOISE), append=False)
    if landmarks != "cover":      # a cover keeps the landmarks it has
        _assert_same(gp, _pair(x[:50], y[:50], kernel, h)[1], x_pred, h)
    assert kernel.landmarks is None or landmarks == "farthest"      # the user's object is untouched


def test_cover_keeps_its_kernel_inside_the_known_region():
    x, y, _, kernel, h = _problem(2, landmarks="cover")
    gp, _ = _pair(x, y, kernel, h)
    fitted = gp.prior.kernel
    gp.update_gp_data(x[:4] + 1e-3, y[:4], noise_variances_new=np.full(4, NOISE))
    assert gp.prior.kernel is fitted
    gp.update_gp_data(x[:1] + 3.0, y[:1], noise_variances_new=np.full(1, NOISE))
    assert len(gp.prior.kernel.landmarks) == len(fitted.landmarks) + 1


@pytest.mark.parametrize("distribution", ["blockwise", "rowwise"])
@pytest.mark.parametrize("dim, landmarks", [(1, "all"), (3, "farthest"), (6, "cover")])
def test_gp2Scale_matches_dense(client, distribution, dim, landmarks):  # noqa: F811
    x, y, x_pred, kernel, h = _problem(dim, landmarks=landmarks)
    gp, _ = _pair(x[:100], y[:100], kernel, h, linalg_mode="sparseLU", gp2Scale=True, dask_client=client,
                  gp2Scale_batch_size=30, gp2Scale_distribution=distribution)
    gp.update_gp_data(x[100:], y[100:], noise_variances_new=np.full(20, NOISE))
    _assert_same(gp, _pair(x, y, kernel, h)[1], x_pred, h)


def test_training_and_its_gradient():
    x, y, _, kernel, h = _problem(2, n=80)
    gp, reference = _pair(x, y, kernel, h)
    assert np.allclose(gp.neg_log_likelihood_gradient(h), reference.neg_log_likelihood_gradient(h),
                       rtol=1e-3, atol=1e-3)
    assert np.allclose(gp.neg_log_likelihood_gradient(), gp.neg_log_likelihood_gradient(h))
    with pytest.raises(NotImplementedError, match="component"): gp.neg_log_likelihood_gradient(h, component=0)
    before = gp.log_likelihood()
    gp.train(hyperparameter_bounds=kernel.hyperparameter_bounds(x, y), n_restarts=1, max_iter=5)
    assert gp.log_likelihood() > before


def test_any_input_space():
    """A graph (shortest paths, no Euclidean embedding needed) and words, given as a list."""
    rng = np.random.default_rng(0)
    p = rng.uniform(size=(90, 2))
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    D = shortest_path(np.where(d < 0.25, d, 0.0), directed=False)
    assert np.all(np.isfinite(D))
    nodes, y = np.arange(80.0)[:, None], np.sin(5 * D[0, :80])

    def distance(a, b): return D[np.ix_(a[:, 0].astype(int), b[:, 0].astype(int))]
    kernel = SLEKernel(sle.farthest_point_landmarks(nodes, 30, distance), distance=distance)
    h = np.array([1.0, 0.8, 1.0, 0.3])
    _assert_same(*_pair(nodes, y, kernel, h), np.arange(80.0, 90.0)[:, None], h)

    words = ["".join(rng.choice(list("ab"), size=6)) for _ in range(40)]
    y = np.array([w.count("a") for w in words], dtype=float)

    def mismatches(a, b): return np.array([[sum(s != t for s, t in zip(u, v)) for v in b] for u in a], dtype=float)
    h = np.array([1.0, 0.8, 1.0, 2.5])
    for landmarks, spacing in ((words[:15], None), ("all", None), ("cover", 1.5)):
        kernel = SLEKernel(landmarks, spacing, distance=mismatches)
        gp, _ = _pair(words[:30], y[:30], kernel, h)
        gp.update_gp_data(words[30:], y[30:], noise_variances_new=np.full(10, NOISE))
        _assert_same(gp, _pair(words, y, kernel, h)[1], ["aaaaaa", "ababab"], h)


def test_modes_that_cannot_hold_a_split_kernel():
    x, y, _, kernel, h = _problem(1)
    with pytest.raises(ValueError, match="split into sparse and low-rank"):
        _pair(x, y, kernel, h, linalg_mode="low_rank_5")


# ---- compression ---------------------------------------------------------------------
def test_compression_is_relative_to_the_noise():
    x, _, _, kernel, h = _problem(2, n=300)
    U = kernel.low_rank_factor(x, h)
    noise = np.full(300, NOISE)
    Uc = la.compress_low_rank_factor(U, noise)
    assert Uc.shape[1] < U.shape[1] / 3
    A = kernel(x, x, h).toarray() + np.diag(noise)
    for tol in (1e-8, 1e-3):
        Uc = la.compress_low_rank_factor(U, noise, {"low_rank_compression_tol": tol})
        change = np.linalg.slogdet(A + U @ U.T)[1] - np.linalg.slogdet(A + Uc @ Uc.T)[1]
        assert -1e-9 < change <= U.shape[1] * tol + 1e-9
    assert la.compress_low_rank_factor(U, noise, {"low_rank_compression_tol": None}) is U
    for V in (np.diag(noise), sparse.diags(noise).tocsr()):
        assert la.compress_low_rank_factor(U, V).shape == la.compress_low_rank_factor(U, noise).shape


# ---- choosing landmarks --------------------------------------------------------------
def test_landmark_rules():
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(0.0, 0.05, (270, 2)), rng.uniform(-1, 1, (30, 2))])      # one dense cluster

    def radius(z): return np.max(sle.nearest_landmark_distance(x, z))
    farthest, drawn, centers = (
        f(x, 40) for f in (sle.farthest_point_landmarks, sle.random_landmarks, sle.kmeans_landmarks))
    assert len(farthest) == len(drawn) == len(centers) == 40
    assert radius(farthest) < radius(drawn)
    cover = sle.cover_landmarks(x, 0.3)
    assert radius(cover) <= 0.3
    assert sle.cover_landmarks(x, 0.3, cover) is cover
    assert np.min(sle.nearest_landmark_distance(cover, cover, exclude_self=True)) > 0.3
    assert len(sle.random_landmarks(x, 1000)) == len(sle.farthest_point_landmarks(x, 1000)) == 300


def test_default_bounds_keep_every_data_point_inside_a_support():
    for ard, dim in ((False, 2), (True, 3)):
        x, y, _, kernel, _ = _problem(dim, ard=ard)
        for k in (kernel, SLEKernel("all", ard=ard)):
            bounds = k.hyperparameter_bounds(x, y)
            assert bounds.shape == (k.n_hyperparameters(dim), 2) and np.all(bounds[:, 0] < bounds[:, 1])
            q = k.for_data(x)._embed(x, bounds[:, 0])[1]
            assert np.all(q > 0.0)


# ---- supports adapted to the density -----------------------------------------------------
def _clustered(dim, n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.uniform(size=(n // 3, dim)), 0.5 + 0.02 * rng.standard_normal((n - n // 3, dim))])
    return x, np.sin(5 * x[:, 0]) + x[:, -1] ** 2, rng.uniform(size=(8, dim))


@pytest.mark.parametrize("landmarks", ["farthest", "all", "cover"])
@pytest.mark.parametrize("dim, ard", [(1, False), (2, True), (6, False)])
@pytest.mark.parametrize("mode", [None, "sparseLU"])
def test_adapted_supports_match_dense_and_follow_the_data(dim, ard, landmarks, mode):
    x, y, x_pred = _clustered(dim)
    z = sle.farthest_point_landmarks(x, 40) if landmarks == "farthest" else landmarks
    kernel = SLEKernel(z, spacing=0.1 if landmarks == "cover" else None, ard=ard, neighbors=5)
    h = np.r_[1.3, 0.8, 1.2, np.full(dim if ard else 1, 1.5)]
    gp, reference = _pair(x, y, kernel, h, linalg_mode=mode)
    _assert_same(gp, reference, x_pred, h)
    # a new point inside the cluster changes the scales there
    new = np.vstack([x[-1:] + 1e-3, x_pred[:2]])
    gp.update_gp_data(new, np.zeros(3), noise_variances_new=np.full(3, NOISE))
    x, y = np.vstack([x, new]), np.r_[y, np.zeros(3)]
    _assert_same(gp, _pair(x, y, kernel, h)[1], x_pred, h)


@pytest.mark.parametrize("ard", [False, True])
def test_adapted_supports_by_definition(ard):
    x, _, x_pred = _clustered(2)
    kernel = SLEKernel("all", neighbors=4, ard=ard).for_data(x)
    distances = sle._distances(x, x)
    scales = np.sort(distances, axis=1)[:, 4]
    assert np.allclose(kernel.scales, scales)
    radius = np.array([1.2, 0.9]) if ard else np.array([1.2])
    u = np.sum(((x_pred[:, None] - x[None]) / radius) ** 2, axis=2) / scales ** 2
    with np.errstate(divide="ignore", over="ignore"):
        phi = np.where(u < 1.0, np.exp(1.5 - 1.5 / np.where(u < 1.0, 1.0 - u, 1.0)), 0.0)
    assert np.allclose(kernel._embed(x_pred, np.r_[1.0, 1.0, 1.5, radius])[0].toarray(), phi)
    # through a distance function the kernel is the same
    if not ard:
        other = SLEKernel("all", neighbors=4, distance=sle._distances).for_data(x)
        assert np.allclose(other.full(x_pred, x, np.r_[1.0, 1.0, 1.5, radius]),
                           kernel.full(x_pred, x, np.r_[1.0, 1.0, 1.5, radius]))
        assert np.allclose(other.hyperparameter_bounds(x, x[:, 0])[3], kernel.hyperparameter_bounds(x, x[:, 0])[3])


def test_adapted_supports_need_data_and_survive_repeated_points():
    with pytest.raises(ValueError, match="neighbors"): SLEKernel("all", neighbors=0)
    fixed = SLEKernel(np.zeros((1, 2)), neighbors=2)
    with pytest.raises(ValueError, match="scales"): fixed(np.zeros((1, 2)), np.zeros((1, 2)), np.ones(4))
    x = np.vstack([np.zeros((6, 2)), np.random.default_rng(0).uniform(size=(10, 2))])
    kernel = SLEKernel("all", neighbors=3).for_data(x)
    assert np.all(kernel.scales > 0.0) and kernel.for_data(x) is kernel
    assert np.all(np.isfinite(kernel.full(x, x, np.array([1.0, 1.0, 1.0, 1.5]))))


@pytest.mark.parametrize("landmarks", ["farthest", "all"])
def test_bounds_of_adapted_supports_keep_every_point_inside_one(landmarks):
    x, y, _ = _clustered(2)
    z = sle.farthest_point_landmarks(x, 30) if landmarks == "farthest" else landmarks
    kernel = SLEKernel(z, neighbors=5).for_data(x)
    low = kernel.hyperparameter_bounds(x, y)[3, 0]
    phi = kernel._embed(x, np.array([1.0, 1.0, 1.0, low]))[0]
    assert np.all(np.diff(phi.indptr) >= (2 if landmarks == "all" else 1))


@pytest.mark.parametrize("distribution", ["blockwise", "rowwise"])
def test_adapted_supports_under_gp2Scale(client, distribution):  # noqa: F811
    x, y, x_pred = _clustered(2)
    h = np.array([1.3, 0.8, 1.2, 1.5])
    gp, reference = _pair(x, y, SLEKernel("all", neighbors=5), h, gp2Scale=True, dask_client=client,
                          gp2Scale_batch_size=50, gp2Scale_distribution=distribution, linalg_mode="sparseLU")
    _assert_same(gp, reference, x_pred, h)


# ---- choosing the kernel by name -----------------------------------------------------------
def _is_sle(gp): return isinstance(gp.prior.kernel, SLEKernel)


def test_auto_switches_to_sle_above_the_limit():
    x = np.random.default_rng(0).uniform(size=(150, 2))
    y, noise, args = np.sin(5 * x[:, 0]), np.full(150, NOISE), {"sle_auto_min_points": 149}
    for kernel in (None, "auto"):
        with pytest.warns(UserWarning, match="sparse SLE kernel"):
            gp = GP(x, y, noise_variances=noise, kernel_function=kernel, args=dict(args))
        assert _is_sle(gp) and gp.kv.mode == "sparseLU" and gp.K.nnz <= 60 * 150
    before = gp.log_likelihood()
    gp.train(method="local", n_restarts=1, max_iter=3)
    assert gp.log_likelihood() > before
    # everything that keeps the Matern kernel
    for changes in (dict(args={"sle_auto_min_points": 150}), dict(kernel_function="matern"), dict(args={}),
                    dict(linalg_mode="Chol"), dict(init_hyperparameters=np.ones(3))):
        assert not _is_sle(GP(x, y, **{**dict(noise_variances=noise, args=dict(args)), **changes}))
    x4 = np.random.default_rng(0).uniform(size=(150, 4))
    assert not _is_sle(GP(x4, y, noise_variances=noise, args=dict(args)))
    assert not _is_sle(GP(x, np.column_stack([y, y]), noise_variances=np.full((150, 2), NOISE), args=dict(args),
                          multi_task_mode="cartesian"))


def test_sle_by_name(client):  # noqa: F811
    x = np.random.default_rng(0).uniform(size=(150, 4))
    y, noise = np.column_stack([np.sin(5 * x[:, 0]), x[:, 1]]), np.full(150, NOISE)
    gp = GP(x, y, noise_variances=noise, kernel_function="sle")
    h = gp.hyperparameters
    _assert_same(gp, GP(x, y, h, noise, kernel_function=gp.prior.kernel.full), x[:3] + 0.01, h)
    assert GP(x, y, h, noise, kernel_function="sle", linalg_mode="Chol").kv.mode == "Chol"
    large = GP(x, y[:, 0], noise_variances=noise, kernel_function="sle", gp2Scale=True, dask_client=client)
    assert _is_sle(large) and large.kv.mode == "sparseLU"
    with pytest.raises(ValueError, match="gp2Scale"): GP(x, y, kernel_function="matern", gp2Scale=True)
    with pytest.raises(ValueError, match="distance"): GP(["a", "b"], np.ones(2), np.ones(4), kernel_function="sle")


@pytest.mark.parametrize("ard", [False, True])
def test_bounds_for_a_number_of_nonzeros(ard):
    x, y, _ = _clustered(2, 600)
    kernel = SLEKernel(neighbors=5, ard=ard).for_data(x)
    bounds = kernel.hyperparameter_bounds(x, y, per_row=30)
    assert 25 < kernel(x, x, bounds[:, 1]).nnz / len(x) < 36
    assert np.all(bounds[:, 0] < bounds[:, 1])


def test_copies_of_a_sparse_LU_gp_work():
    x, y, x_pred, kernel, h = _problem(2)
    gp, _ = _pair(x, y, kernel, h, linalg_mode="sparseLU")
    for other in (copy.deepcopy(gp), pickle.loads(pickle.dumps(gp))):
        assert np.allclose(other.posterior_covariance(x_pred)["S"], gp.posterior_covariance(x_pred)["S"], atol=1e-10)
        assert np.isclose(other.kv.logdet(), gp.kv.logdet())
        other.update_gp_data(x_pred[:2], np.zeros(2), noise_variances_new=np.full(2, NOISE))
        assert len(other.x_data) == len(x) + 2 and len(gp.x_data) == len(x)
