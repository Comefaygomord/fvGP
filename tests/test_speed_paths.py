"""The fast paths must give what the plain formulas give.

Each reference below is the textbook computation; the code under test is the blocked, threaded,
symmetric or on-device version of it. PyTorch on the CPU stands in for the GPU: the same code
runs, on another device.
"""
import copy
import pickle

import numpy as np
import pytest
import scipy.sparse as sparse

import fvgp.gp_dense as gp_dense
import fvgp.gp_lin_alg as gp_lin_alg
import fvgp.kernels as kernels
from fvgp import GP, sle
from fvgp.gp_training import GPtraining

TORCH_ON_CPU = {"GPU_engine": "torch", "GPU_device": "cpu"}


def _data(n=60, dim=2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, dim))
    return x, np.sin(6 * x[:, 0]) + np.cos(5 * x[:, -1]), rng


def _reference_matern(x1, x2, hps):
    d = np.sqrt(sum(np.subtract.outer(x1[:, i], x2[:, i]) ** 2 / hps[1 + i] ** 2 for i in range(x1.shape[1])))
    return hps[0] * (1 + np.sqrt(3) * d) * np.exp(-np.sqrt(3) * d)


def _reference_gradient(gp, hps, noise):
    """d(-log L)/dh from the definition, one dense solve per hyperparameter."""
    x, y = gp.x_data, gp.y_data[:, 0] - np.mean(gp.y_data)
    KV = _reference_matern(x, x, hps) + np.diag(noise)
    alpha, gradient = np.linalg.solve(KV, y), []
    for i in range(len(hps)):
        up, down = hps.copy(), hps.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        dK = (_reference_matern(x, x, up) - _reference_matern(x, x, down)) / 2e-6
        gradient.append(-0.5 * (alpha @ dK @ alpha - np.trace(np.linalg.solve(KV, dK))))
    return np.array(gradient)


# ---- kernels in blocks ---------------------------------------------------------------
@pytest.mark.parametrize("threads", ["1", "3", "not a number"])
def test_blocks_and_threads_do_not_change_a_kernel(monkeypatch, threads):
    monkeypatch.setenv("OMP_NUM_THREADS", threads)
    monkeypatch.setattr(kernels, "_PARALLEL_ENTRIES", 100)
    monkeypatch.setattr(kernels, "_BLOCK_ENTRIES", 500)
    x, _, rng = _data(70, 3)
    x2, hps = rng.random((40, 3)), np.array([2.0, 0.3, 0.5, 0.7])
    K = kernels.matern_anisotropic_diff1(x, x2, hps)
    assert np.allclose(K, _reference_matern(x, x2, hps), rtol=1e-13, atol=0)
    d = kernels.get_anisotropic_distance_matrix(x, x2, hps[1:])
    assert np.allclose(hps[0] * kernels.matern_kernel_diff1(d, 1.0), K, rtol=1e-13, atol=0)
    assert np.array_equal(kernels.exponential_kernel(d, length=0.5), np.exp(-d / 0.5))
    # a length scale per entry is no scalar: evaluated in one piece, as before
    assert np.array_equal(kernels.exponential_kernel(d, d + 1.0), np.exp(-d / (d + 1.0)))
    assert np.allclose(kernels.get_distance_matrix(x, x2), np.linalg.norm(x[:, None] - x2[None], axis=2))

    dK = kernels.matern_anisotropic_diff1_grad(x, x, np.append(hps, 9.0))
    assert np.all(dK[4] == 0.0)                      # not a hyperparameter of this kernel
    for i in range(4):
        up, down = hps.copy(), hps.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        assert np.allclose(dK[i], (_reference_matern(x, x, up) - _reference_matern(x, x, down)) / 2e-6, atol=1e-8)
    G = rng.random((70, 70))
    G = G + G.T
    assert np.allclose(kernels.matern_anisotropic_diff1_contraction(x, hps, G), np.einsum('ij,hij->h', G, dK[:4]))


def test_distances_keep_their_digits_far_from_the_origin():
    x = 1.7e9 + np.arange(5.0)[:, None]              # time stamps, one second apart
    hps = np.array([1.0, 3.0])
    near = kernels.matern_anisotropic_diff1(x - 1.7e9, x - 1.7e9, hps)
    assert np.array_equal(kernels.matern_anisotropic_diff1(x, x, hps), near)
    dense = kernels.wendland_anisotropic_gp2Scale_cpu(x, x, hps)
    assert np.allclose(kernels.wendland_anisotropic_gp2Scale_default(x, x, hps).toarray(), dense, atol=1e-15)


def test_too_few_length_scales_are_an_error():
    x = np.zeros((3, 2))
    with pytest.raises(IndexError, match="length scales"): kernels.matern_anisotropic_diff1(x, x, np.array([1.0, 1.0]))


# ---- dense linear algebra ------------------------------------------------------------
def test_rank_n_update_inverse_and_quadratic_diagonal():
    rng = np.random.default_rng(1)
    A = rng.random((50, 50))
    A = A @ A.T + 5 * np.identity(50)
    L = gp_lin_alg.calculate_Chol_factor(A[:42, :42])
    assert np.array_equal(L, np.tril(L))
    updated = gp_lin_alg.update_Chol_factor(L, A)
    assert np.allclose(updated, np.linalg.cholesky(A), rtol=1e-12)
    inverse = gp_lin_alg.calculate_inv_from_chol(updated)
    assert np.array_equal(inverse, inverse.T) and np.allclose(inverse, np.linalg.inv(A), rtol=1e-10)
    assert np.allclose(gp_lin_alg._mirror_lower(np.tril(A).copy(), block=7), A)
    k = rng.random((50, 6))
    assert np.allclose(gp_lin_alg.calculate_Chol_quadratic_diagonal(updated, k), np.diag(k.T @ np.linalg.solve(A, k)))
    A[45, 45] = -1.0
    with pytest.raises(gp_lin_alg.NonPositiveDefiniteError): gp_lin_alg.update_Chol_factor(L, A)
    singular = np.identity(3)
    singular[1, 1] = 0.0
    with pytest.raises(gp_lin_alg.NonPositiveDefiniteError): gp_lin_alg.calculate_inv_from_chol(singular)


@pytest.mark.parametrize("mode", ["Chol", "CholInv", "Inv", "sparseLU"])
def test_gradient_matches_its_definition_in_every_mode(mode):
    x, y, _ = _data()
    hps, noise = np.array([1.3, 0.4, 0.6]), np.linspace(0.01, 0.03, 60)
    gp = GP(x, y, hps, noise, linalg_mode=mode)
    trial = hps * 1.1
    assert np.allclose(gp.neg_log_likelihood_gradient(trial), _reference_gradient(gp, trial, noise), rtol=1e-5)
    before = gp.posterior_covariance(x[:5], variance_only=True)["v(x)"]
    assert np.allclose(gp.neg_log_likelihood_gradient(), _reference_gradient(gp, hps, noise), rtol=1e-5)
    assert np.array_equal(gp.posterior_covariance(x[:5], variance_only=True)["v(x)"], before)   # state untouched


def test_gradient_of_a_sparse_kernel_and_of_an_indefinite_matrix():
    x, y, _ = _data(40)
    hps, noise = np.array([1.0, 0.5, 0.5]), np.full(40, 0.05)
    dense = GP(x, y, hps, noise, kernel_function=kernels.wendland_anisotropic_gp2Scale_cpu)
    thin = GP(x, y, hps, noise, kernel_function=kernels.wendland_anisotropic_gp2Scale_default, linalg_mode="Chol")
    lu = GP(x, y, hps, noise, kernel_function=kernels.wendland_anisotropic_gp2Scale_default, linalg_mode="sparseLU")
    expected = dense.neg_log_likelihood_gradient(hps)
    for gp in (thin, lu): assert np.allclose(gp.neg_log_likelihood_gradient(hps), expected, rtol=1e-6)

    def indefinite(x1, x2, h): return -h[0] * _reference_matern(x1, x2, np.array([1.0, 0.4, 0.4]))
    gp = GP(x, y, np.array([1.0]), noise, kernel_function=indefinite, linalg_mode="Inv")
    KV = indefinite(x, x, [1.0]) + np.diag(noise)
    alpha = np.linalg.solve(KV, y - y.mean())
    dK = indefinite(x, x, [1.0])
    assert np.allclose(gp.neg_log_likelihood_gradient(np.array([1.0])),
                       -0.5 * (alpha @ dK @ alpha - np.trace(np.linalg.solve(KV, dK))), rtol=1e-5)


def test_training_factors_once_per_point_and_forgets_afterwards(monkeypatch):
    x, y, _ = _data(40)
    gp = GP(x, y, np.array([1.0, 0.4, 0.4]), np.full(40, 0.01))
    ml, calls = gp.marginal_likelihood, []
    original = gp_dense.DenseFactor.of_matrix.__func__
    monkeypatch.setattr(gp_dense.DenseFactor, "of_matrix",
                        classmethod(lambda cls, *a, **k: calls.append(1) or original(cls, *a, **k)))
    # during training a GP this small factors through its stored pair distances
    from_pairs = gp_dense.PairDistances.factor
    monkeypatch.setattr(gp_dense.PairDistances, "factor", lambda self, *a: calls.append(1) or from_pairs(self, *a))
    trial = np.array([1.2, 0.3, 0.5])
    expected = ml.neg_log_likelihood(trial), ml.neg_log_likelihood_gradient(trial)
    assert len(calls) == 2
    with ml.keep_last_evaluation():
        np.testing.assert_allclose(ml.neg_log_likelihood(trial), expected[0], rtol=1e-12)
        np.testing.assert_allclose(ml.neg_log_likelihood_gradient(trial), expected[1], rtol=1e-10)
        assert len(calls) == 3
        ml.neg_log_likelihood(trial * 1.1)
        assert len(calls) == 4
    assert ml._last_evaluation is None
    gp.train(hyperparameter_bounds=np.array([[0.1, 10.], [0.05, 5.], [0.05, 5.]]), n_restarts=1, max_iter=5)
    assert ml._last_evaluation is None and not ml._keep_evaluation


# ---- the GPU path, with PyTorch on the CPU ---------------------------------------------
def test_likelihood_on_the_device_matches_the_host():
    pytest.importorskip("torch")
    x, y, rng = _data()
    noise, trial = np.full(60, 0.01), np.array([1.2, 0.3, 0.5])
    x_new, x_pred = rng.random((7, 2)), rng.random((9, 2))
    user_kernel = lambda x1, x2, h: _reference_matern(x1, x2, h)
    for kernel in (None, user_kernel):
        for columns in (y, np.column_stack([y, y ** 2])):
            host = GP(x, columns, trial, noise, kernel_function=kernel)
            device = GP(x, columns, trial, noise, kernel_function=kernel, compute_device="gpu", args=dict(TORCH_ON_CPU))
            for h in (None, trial * 1.1):
                assert np.isclose(host.log_likelihood(h), device.log_likelihood(h), rtol=1e-11)
                assert np.allclose(host.neg_log_likelihood_gradient(h), device.neg_log_likelihood_gradient(h), rtol=1e-7)
            for gp in (host, device):
                gp.update_gp_data(x_new, np.ones((7,) + columns.shape[1:]), noise_variances_new=np.full(7, 0.02))
            assert np.allclose(host.posterior_mean(x_pred)["m(x)"], device.posterior_mean(x_pred)["m(x)"])
            assert np.allclose(host.posterior_covariance(x_pred)["v(x)"],
                               device.posterior_covariance(x_pred, variance_only=True)["v(x)"])
    device = GP(x, y, trial, noise, compute_device="gpu", args=dict(TORCH_ON_CPU), linalg_mode="CholInv")
    assert np.allclose(device.kv.KVinv, GP(x, y, trial, noise, linalg_mode="CholInv").kv.KVinv)
    # one step on another device: the factor goes through the host
    split = GP(x, y, trial, noise, compute_device="gpu", args={**TORCH_ON_CPU, "Chol_solve_compute_device": "cpu"})
    assert np.allclose(split.neg_log_likelihood_gradient(trial), GP(x, y, trial, noise).neg_log_likelihood_gradient(trial))


@pytest.mark.parametrize("n", [1, 512, 1100])
def test_inverse_on_the_device(n):
    x = np.random.default_rng(0).random((n, 2))
    K = kernels.matern_anisotropic_diff1(x, x, np.array([1.0, 0.3, 0.3])) + 0.01 * np.identity(n)
    engine = {"GPU_engine": "torch", "GPU_device": "cpu"}
    inverse = gp_dense.DenseFactor.of_matrix(K, "gpu", engine).inverse().numpy()
    assert np.allclose(inverse, inverse.T, rtol=1e-12) and np.allclose(inverse, np.linalg.inv(K), rtol=1e-9, atol=1e-9)


def test_a_factor_is_sent_to_the_device_once_and_freed_with_its_array(monkeypatch):
    pytest.importorskip("torch")
    x, y, rng = _data()
    gp = GP(x, y, np.array([1.0, 0.4, 0.4]), np.full(60, 0.01), compute_device="gpu", args=dict(TORCH_ON_CPU))
    sent = []
    original = gp_lin_alg._to_device
    monkeypatch.setattr(gp_lin_alg, "_to_device", lambda a, *r: sent.append(np.shape(a)) or original(a, *r))
    for _ in range(3): gp.posterior_covariance(x[:4], variance_only=True)
    gp.update_gp_data(rng.random((2, 2)), np.ones(2), noise_variances_new=np.full(2, 0.01), rank_n_update=True)
    gp.posterior_covariance(x[:4], variance_only=True)
    assert (60, 60) not in sent and (62, 62) not in sent and (2, 62) in sent
    key = id(gp.kv.Chol_factor)
    assert key in gp_lin_alg._DEVICE_COPIES
    gp.kv.Chol_factor = None
    assert key not in gp_lin_alg._DEVICE_COPIES


def test_device_failures_are_named(monkeypatch):
    pytest.importorskip("torch")
    bad = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(gp_lin_alg.NonPositiveDefiniteError): gp_dense.DenseFactor.of_matrix(bad, "gpu", TORCH_ON_CPU)
    x = np.zeros((3, 1))
    with pytest.raises(gp_lin_alg.NonPositiveDefiniteError, match="near-duplicate"):
        gp_dense.DenseFactor.of_default_kernel(x, np.array([1.0, 1.0]), np.full(3, -0.1), "torch", TORCH_ON_CPU)

    def no_memory(*a): raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(gp_dense, "_device_cholesky", no_memory)
    monkeypatch.setattr(gp_lin_alg, "_device_cholesky", no_memory)
    good = np.identity(3)
    for call in (lambda: gp_dense.DenseFactor.of_matrix(good, "gpu", TORCH_ON_CPU),
                 lambda: gp_dense.DenseFactor.of_default_kernel(x, np.ones(2), np.ones(3), "torch", TORCH_ON_CPU),
                 lambda: gp_lin_alg.calculate_Chol_factor(good, "gpu", TORCH_ON_CPU)):
        with pytest.raises(RuntimeError, match="out of memory"): call()


def test_apple_gpus_fall_back_to_the_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(gp_lin_alg, "get_gpu_engine", lambda args: "torch")
    monkeypatch.setattr(gp_lin_alg, "_torch_gpu_device", lambda args=None: torch.device("mps"))
    A = np.array([[2.0, 0.5], [0.5, 1.0]])
    with pytest.warns(UserWarning, match="double precision"): L = gp_lin_alg.calculate_Chol_factor(A, "gpu", {})
    assert np.allclose(np.tril(L), np.linalg.cholesky(A))


# ---- sparse factorization --------------------------------------------------------------
def _sparse_covariance(n=400, r=0.1, seed=0):
    x = np.random.default_rng(seed).random((n, 2))
    return (kernels.wendland_anisotropic_gp2Scale_default(x, x, np.array([1.0, r, r])) + 0.01 * sparse.identity(n)).tocsr()


@pytest.mark.parametrize("choice", ["auto", "mmd", "metis", "colamd"])
def test_every_ordering_solves_the_same_system(choice):
    if choice == "metis": pytest.importorskip("pymetis")
    A = _sparse_covariance()
    LU = gp_lin_alg.calculate_sparse_LU_factor(A, args={"sparse_LU_ordering": choice})
    b = np.random.default_rng(1).random((400, 3))
    assert np.allclose(A @ gp_lin_alg.calculate_LU_solve(LU, b), b, atol=1e-10)
    assert np.isclose(gp_lin_alg.calculate_LU_logdet(LU), np.linalg.slogdet(A.toarray())[1], rtol=1e-11)
    copied = pickle.loads(pickle.dumps(LU))
    assert np.allclose(copied.solve(b), LU.solve(b)) and copied.L.shape == (400, 400) and copied.U.shape == (400, 400)


def test_an_ordering_is_reused_while_it_fits(monkeypatch):
    pytest.importorskip("pymetis")
    made = []
    original = gp_lin_alg.nested_dissection_ordering
    monkeypatch.setattr(gp_lin_alg, "nested_dissection_ordering", lambda M: made.append(1) or original(M))
    monkeypatch.setattr(gp_lin_alg, "_NESTED_DISSECTION_MIN_SIZE", 100)
    first = gp_lin_alg.calculate_sparse_LU_factor(_sparse_covariance())
    similar = gp_lin_alg.calculate_sparse_LU_factor(_sparse_covariance(r=0.095), ordering=first.ordering)
    assert len(made) == 1 and similar.ordering == first.ordering
    for other in (_sparse_covariance(r=0.2), _sparse_covariance(n=300)):
        gp_lin_alg.calculate_sparse_LU_factor(other, ordering=first.ordering)
    assert len(made) == 3


def test_other_matrices_keep_the_pivoted_factorization():
    b = np.ones((3, 1))
    unsymmetric = sparse.csr_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [4.0, 0.0, 1.0]]))
    indefinite = sparse.csr_matrix(np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    zero_pivot = sparse.csr_matrix(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    for A in (unsymmetric, indefinite, zero_pivot):
        assert np.allclose(A @ gp_lin_alg.calculate_sparse_LU_factor(A).solve(b), b)
    with pytest.raises(ValueError, match="sparse_LU_ordering"):
        gp_lin_alg.calculate_sparse_LU_factor(unsymmetric, args={"sparse_LU_ordering": "best"})


def test_a_sparse_lu_gp_can_be_copied():
    x, y, _ = _data(50)
    gp = GP(x, y, np.array([1.0, 1.0, 1.0, 0.3]), np.full(50, 0.01), kernel_function=sle.SLEKernel(), linalg_mode="sparseLU")
    expected = gp.posterior_covariance(x[:3], variance_only=True)["v(x)"]
    for other in (copy.deepcopy(gp), pickle.loads(pickle.dumps(gp))):
        assert np.allclose(other.posterior_covariance(x[:3], variance_only=True)["v(x)"], expected)


def test_the_default_gp2Scale_kernel_is_the_dense_one_without_its_zeros():
    x, _, rng = _data(80, 3)
    x2, hps = rng.random((30, 3)), np.array([1.5, 0.3, 0.4, 0.5])
    K = kernels.wendland_anisotropic_gp2Scale_default(x, x2, hps)
    dense = kernels.wendland_anisotropic_gp2Scale_cpu(x, x2, hps)
    assert np.allclose(K.toarray(), dense, atol=1e-15) and K.nnz == np.count_nonzero(dense)
    assert kernels.wendland_anisotropic_gp2Scale_default(x, x2 + 9.0, hps).nnz == 0
    assert kernels.wendland_anisotropic_gp2Scale_default(x[:0], x2, hps).shape == (0, 30)


def test_a_singular_matrix_is_an_error_with_and_without_pivoting():
    with pytest.raises(RuntimeError, match="singular"):
        gp_lin_alg.calculate_sparse_LU_factor(sparse.csr_matrix(np.diag([1.0, 0.0, 1.0])))


def test_rank_one_update_and_kernel_derivative_stack():
    A = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 3.0]])
    L = np.linalg.cholesky(A[:2, :2])
    assert np.allclose(gp_lin_alg.cholesky_update_rank_1(L, A[:2, 2], A[2, 2]), np.linalg.cholesky(A))
    x, y, _ = _data(12)
    hps = np.array([1.0, 0.4, 0.6])
    exact = kernels.matern_anisotropic_diff1_grad(x, x, hps)
    assert np.array_equal(GP(x, y, hps, np.full(12, 0.01)).prior.dk_dh(x, x, hps), exact)
    for per_direction in (False, True):
        gp = GP(x, y, hps, np.full(12, 0.01), kernel_function=_reference_matern, gradient_per_direction=per_direction)
        dK = [gp.prior.dk_dh(x, x, hps, i) for i in range(3)] if per_direction else gp.prior.dk_dh(x, x, hps)
        assert np.allclose(dK, exact, atol=1e-6)


def test_a_sparse_factorization_failure_names_the_hyperparameters(monkeypatch):
    x, y, _ = _data(20)
    gp = GP(x, y, np.array([1.0, 0.4, 0.4]), np.full(20, 0.01), linalg_mode="sparseLU")

    def boom(*a, **k): raise RuntimeError("factorization exploded")
    monkeypatch.setattr(gp.marginal_likelihood, "compute_new_KVlogdet_KVinvY", boom)
    with pytest.raises(Exception, match="Linear algebra failed.*exploded"): gp.log_likelihood(np.array([1.1, 0.4, 0.4]))


# ---- training ---------------------------------------------------------------------------
def test_pair_distances_give_the_kernel_and_its_gradient():
    x, y, rng = _data(70, 3)
    noise, hps = np.full(70, 1e-2), np.array([1.3, 0.4, 0.5, 0.9])
    gp = GP(x, y, hps, noise_variances=noise)
    outside = gp.log_likelihood(hps * 1.1), gp.neg_log_likelihood_gradient(hps * 1.1)
    with gp.marginal_likelihood.keep_last_evaluation():
        inside = gp.log_likelihood(hps * 1.1), gp.neg_log_likelihood_gradient(hps * 1.1)
        assert gp.marginal_likelihood._pairs is not None
        other = gp.neg_log_likelihood_gradient(hps)     # not the point the pairs were evaluated at
    assert gp.marginal_likelihood._pairs is None
    np.testing.assert_allclose(inside[0], outside[0], rtol=1e-12)
    np.testing.assert_allclose(inside[1], outside[1], rtol=1e-9)
    np.testing.assert_allclose(other, _reference_gradient(gp, hps, noise), rtol=1e-4)


@pytest.mark.parametrize("n", [1, 5, 64, 65, 200])
def test_a_triangle_of_the_inverse_is_the_inverse(n):
    A = np.random.default_rng(n).random((n, n))
    A = A @ A.T + n * np.eye(n)
    L = gp_lin_alg.calculate_Chol_factor(A)
    reference = np.linalg.inv(A)
    np.testing.assert_allclose(gp_lin_alg.calculate_inv_from_chol(L), reference, atol=1e-12)
    np.testing.assert_allclose(np.triu(gp_lin_alg.calculate_inv_from_chol(L, triangle=True)),
                               np.triu(reference), atol=1e-12)


def _train(gp, seed=0, **kwargs):
    np.random.seed(seed)
    gp.train(hyperparameter_bounds=np.array([[1e-2, 1e2], [1e-2, 1e1], [1e-2, 1e1]]), **kwargs)
    return gp.log_likelihood()


def test_restarts_on_a_subset_reach_the_same_optimum(monkeypatch):
    monkeypatch.setattr("fvgp.gp._SUBSET_MIN_POINTS", 200)
    monkeypatch.setattr("fvgp.gp._SUBSET_POINTS", 60)
    x, y, rng = _data(240)
    y = y + 0.1 * rng.normal(size=240)
    sizes, train = [], GP.train
    monkeypatch.setattr(GP, "train", lambda self, *a, **k: (sizes.append(len(self.x_data)), train(self, *a, **k))[1])
    likelihood = {}
    for on_subset in (True, False):
        gp = GP(x, y, np.array([1.0, 0.5, 0.5]), noise_variances=np.full(240, 1e-2))
        likelihood[on_subset] = _train(gp, restart_on_subset=on_subset)
    assert sizes == [240, 60, 240]
    assert abs(likelihood[True] - likelihood[False]) < 0.01


def test_without_a_gp_on_a_subset_all_restarts_use_all_the_data(monkeypatch):
    monkeypatch.setattr("fvgp.gp._SUBSET_MIN_POINTS", 40)
    monkeypatch.setattr("fvgp.gp._SUBSET_POINTS", 10)
    x, y, _ = _data(40)

    def noise(x, hps):
        assert len(x) == 40
        return np.full(40, 1e-2)
    gp = GP(x, y, np.array([1.0, 0.5, 0.5]), noise_function=noise)
    before = gp.log_likelihood()
    assert gp._optimum_on_subset(np.array([[1e-2, 1e2]] * 3), gp.hyperparameters) is None
    assert _train(gp, n_restarts=2) > before


def test_a_subset_of_a_list_of_points_and_a_better_start(monkeypatch):
    monkeypatch.setattr("fvgp.gp._SUBSET_POINTS", 12)
    points = [[float(i)] for i in range(48)]

    def kernel(x1, x2, hps):
        return hps[0] * np.exp(-np.abs(np.subtract.outer([p[0] for p in x1], [p[0] for p in x2])) / hps[1])
    gp = GP(points, np.sin(np.arange(48) / 5), np.array([1.0, 2.0]), noise_variances=np.full(48, 1e-2),
            kernel_function=kernel)
    bounds = np.array([[1e-2, 1e2], [1e-1, 1e2]])
    start, curvature = gp._optimum_on_subset(bounds, np.array([1.0, 2.0]), n_restarts=2)
    assert np.all(np.linalg.eigvalsh(curvature) > 0)
    assert gp.log_likelihood(start) >= gp.log_likelihood()
    # the start is kept where the subset does worse
    gp.train(hyperparameter_bounds=bounds, n_restarts=5)
    kept, curvature = gp._optimum_on_subset(bounds, gp.hyperparameters, max_iter=1)
    np.testing.assert_array_equal(kept, gp.hyperparameters)
    assert curvature is None


def test_local_optimization_in_log_coordinates():
    x, y, rng = _data(60)
    y = y + 0.1 * rng.normal(size=60)
    gp = GP(x, y, np.array([1.0, 0.5, 0.5]), noise_variances=np.full(60, 1e-2))
    bounds, seen = np.array([[1e-2, 1e2], [1e-2, 1e1], [1e-2, 1e1]]), []
    found = [gp.trainer.local_optimize(gp.marginal_likelihood.neg_log_likelihood,
                                       gp.marginal_likelihood.neg_log_likelihood_gradient, None,
                                       bounds, gp.hyperparameters, tolerance=1e-8, n_restarts=1, log_scale=log,
                                       callback=lambda x, f, start, iteration: seen.append(x)) for log in ("auto", False)]
    assert np.all(np.array(seen) >= bounds[:, 0]) and np.all(np.array(seen) <= bounds[:, 1])
    np.testing.assert_allclose(found[0][0], found[1][0], rtol=1e-2)


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_local_training_reaches_the_optimum(seed):
    # the first stopping criterion alone ends 6 to 104 below the optimum on these data, and logarithmic
    # coordinates from the start end in the optimum where everything is noise
    rng = np.random.default_rng(seed)
    x = rng.random((150, 8))
    y = 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - .5) ** 2 + 5 * x[:, 3] + rng.normal(size=150)
    gp = GP(x, y)
    gp.train(n_restarts=1)
    reached = gp.log_likelihood()
    gp.train(n_restarts=1, tolerance=1e-7)
    assert reached > gp.log_likelihood() - 0.1


def test_the_final_local_run_reports_and_stops():
    def f(x): return float(np.sum(np.log(x) ** 2))
    def df(x): return 2 * np.log(x) / x
    bounds, seen = np.array([[1e-2, 1e2]] * 2), []
    def run(**kw):
        seen.clear()
        return GPtraining.local_optimize(f, df, None, bounds, np.array([50., 30.]), n_restarts=2,
                                         callback=lambda x, f, start, iteration: seen.append((start, iteration)), **kw)
    np.testing.assert_allclose(run()[0], 1., atol=1e-3)
    assert sorted({start for start, _ in seen}) == [0, 1]
    # stopped: no further start and no final run
    run(early_stop=lambda: True)
    assert {start for start, _ in seen} == {0} and len(seen) == 1


# ---- appending and the posterior --------------------------------------------------------
def test_dense_product_is_the_matrix_product():
    rng = np.random.default_rng(0)
    A, B = rng.random((7, 5)), rng.random((5, 3))
    for a in (A, np.asfortranarray(A), A[::1, :], np.repeat(A, 2, axis=1)[:, ::2]):
        for b in (B, np.asfortranarray(B)):
            np.testing.assert_allclose(gp_lin_alg.dense_product(a, b), A @ B, rtol=1e-14)
    np.testing.assert_allclose(gp_lin_alg.dense_product(A, B[:, 0]), A @ B[:, 0])
    np.testing.assert_allclose(gp_lin_alg.dense_product(sparse.csr_matrix(A), B), A @ B)
    with pytest.raises(ValueError, match="do not match"): gp_lin_alg.dense_product(A, B.T)


@pytest.mark.parametrize("n", [30, 700])      # 700 x 700 entries are copied by several threads
def test_an_appended_gp_is_the_gp_of_all_the_data(n):
    x, y, _ = _data(n + 3)
    noise, hps = np.linspace(1e-2, 2e-2, n + 3), np.array([1.0, 0.5, 0.5])
    whole = GP(x, y, hps, noise_variances=noise, prior_mean_function=lambda x, h: np.zeros(len(x)))
    parts = GP(x[:n], y[:n], hps, noise_variances=noise[:n], prior_mean_function=lambda x, h: np.zeros(len(x)))
    parts.update_gp_data(x[n:n + 1], y[n:n + 1], noise_variances_new=noise[n:n + 1])
    parts.update_gp_data(x[n + 1:], y[n + 1:], noise_variances_new=noise[n + 1:])
    np.testing.assert_allclose(parts.K, whole.K, atol=1e-14)
    np.testing.assert_allclose(parts.kv.Chol_factor, whole.kv.Chol_factor, atol=1e-10)
    np.testing.assert_allclose(parts.log_likelihood(), whole.log_likelihood(), rtol=1e-10)
    new = np.random.default_rng(1).random((9, 2))
    a, b = parts.posterior_covariance(new), whole.posterior_covariance(new)
    np.testing.assert_allclose(a["S"], b["S"], atol=1e-10)
    k = _reference_matern(x, new, hps)
    S = _reference_matern(new, new, hps) - k.T @ np.linalg.solve(_reference_matern(x, x, hps) + np.diag(noise), k)
    np.testing.assert_allclose(b["S"], S, atol=1e-10)


# ---- SLE --------------------------------------------------------------------------------
def _sle_points(kind):
    rng = np.random.default_rng(3)
    if kind == "uniform": return rng.random((300, 2))
    if kind == "grid": return np.stack(np.meshgrid(*[np.arange(17.0)] * 2), -1).reshape(-1, 2)
    if kind == "few": return rng.random((5, 2))
    # clusters of very different densities, some points repeated: far more than 8 neighbors are needed
    return np.vstack([rng.normal(size=(80, 2)) * s + c for s, c in ((1e-3, 0), (1e-1, 3), (1.0, 9))] + [np.zeros((12, 2))])


@pytest.mark.parametrize("kind", ["uniform", "grid", "few", "clusters"])
@pytest.mark.parametrize("neighbors", [None, 4])
def test_sle_neighbor_searches_match_the_dense_ones(kind, neighbors):
    x = _sle_points(kind)
    trees = sle.SLEKernel(neighbors=neighbors).for_data(x)
    dense = sle.SLEKernel(neighbors=neighbors, distance=lambda a, b: sle._distances(a, b)).for_data(x)
    for per_row in (None, 12):
        np.testing.assert_allclose(trees.hyperparameter_bounds(x, x[:, 0], per_row),
                                   dense.hyperparameter_bounds(x, x[:, 0], per_row), rtol=1e-10)
    hps = np.array([1.2, 0.7, 1.0, 1.7 if neighbors else 1.1])
    np.testing.assert_allclose(trees(x, x, hps).toarray(), dense(x, x, hps).toarray(), atol=1e-12)
    np.testing.assert_allclose(trees(x, x.copy(), hps).toarray(), trees(x, x, hps).toarray(), atol=1e-14)


def test_the_radius_search_never_builds_a_full_matrix(monkeypatch):
    x = np.random.default_rng(0).random((2000, 2))
    kernel, stored, call = sle.SLEKernel(neighbors=10).for_data(x), [], sle.SLEKernel.__call__

    def counted(self, x1, x2, hps):
        S = call(self, x1, x2, hps)
        stored.append(S.nnz / S.shape[0])
        return S
    monkeypatch.setattr(sle.SLEKernel, "__call__", counted)
    kernel.hyperparameter_bounds(x, x[:, 0], per_row=50)
    assert max(stored) < 400                          # out of 2000: doubling a radius in 2-D adds a factor 4


def test_variances_at_many_points_are_the_diagonal_of_the_covariance():
    x, y, rng = _data(40)
    new, shapes = rng.random((150, 2)), []

    def kernel(x1, x2, hps):
        shapes.append((len(x1), len(x2)))
        return _reference_matern(x1, x2, hps)
    for chosen in (kernel, "sle"):
        gp = GP(x, y, noise_variances=np.full(40, 1e-2), kernel_function=chosen,
                init_hyperparameters=np.array([1.0, 0.5, 0.5] + [1.7] * (chosen == "sle")))
        whole = gp.posterior_covariance(new)
        shapes.clear()
        np.testing.assert_allclose(gp.posterior_covariance(new, variance_only=True)["v(x)"], whole["v(x)"], atol=1e-11)
        assert (150, 150) not in shapes


def test_a_gpu_gradient_frees_its_matrices_at_once():
    """A reference cycle kept two n x n matrices on the GPU per gradient until the garbage collector
    ran, and training ran out of memory at 10000 points."""
    torch = pytest.importorskip("torch")
    import gc
    import weakref
    n = 2 * gp_dense._DEVICE_BLOCK + 10
    x = np.random.default_rng(0).random((n, 2))
    gc.collect()
    gc.disable()
    try:
        factor = gp_dense.DenseFactor.of_default_kernel(x, np.array([1., .5, .5]), np.full(n, .1), "torch", TORCH_ON_CPU)
        inverse = factor.inverse()
        L = factor.factor
        assert torch.allclose(inverse @ (L @ L.T), torch.eye(n, dtype=torch.float64), atol=1e-8)
        matrices = [weakref.ref(L), weakref.ref(inverse)]
        del L, factor, inverse
        assert [matrix() for matrix in matrices] == [None, None]
    finally:
        gc.enable()


@pytest.mark.parametrize("columns", [1, 3])
def test_the_likelihood_derivative_on_the_gpu_path_is_that_of_the_cpu(columns):
    pytest.importorskip("torch")
    import torch
    rng = np.random.default_rng(1)
    n = gp_dense._DEVICE_BLOCK + 30
    A, B = rng.random((n, n)), rng.random((n, columns))
    A = A + A.T
    host = gp_dense.LikelihoodDerivative(A.copy(), B)
    device = gp_dense.LikelihoodDerivative(torch.tensor(A), B, "torch", TORCH_ON_CPU)
    assert np.allclose(device.host_G, host.host_G, rtol=1e-12)
