"""linalg_mode="distributedCG": K in strips on the dask workers, against dense linear algebra."""
import gc
import os
import pickle
import signal
import time

import numpy as np
import pytest
from distributed import Client, LocalCluster
from distributed.utils_test import client, loop, cluster_fixture, loop_in_thread, cleanup  # noqa: F401
from scipy import sparse

from fvgp import GP
from fvgp.distributed_solver import RowStrip, StripCluster, _quadrature, spatial_order, strip_boundaries
from fvgp.kernels import wendland_anisotropic_gp2Scale_cpu, wendland_anisotropic_gp2Scale_default
from fvgp.sle import SLEKernel

HPS = np.array([1.3, 0.25, 0.3])
TIGHT = {"sparse_cg_tol": 1e-10}


def _problem(n=400, columns=2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    y = np.column_stack([np.sin((k + 4) * x[:, 0]) + 0.1 * rng.normal(size=n) for k in range(columns)])
    return x, y, rng.uniform(0.01, 0.03, n)


def _matrix(x, noise, weights=(1, 2, 1), kernel=wendland_anisotropic_gp2Scale_default, hps=HPS, batch_size=90,
            rowwise=False):
    """K + V in strips in this process, and the same matrix dense."""
    strips = StripCluster(None, x, kernel, 3, batch_size, rowwise, list(weights))
    dense = kernel(x, x, hps)
    dense = dense.toarray() if sparse.issparse(dense) else dense
    return strips.covariance(hps, {}).add_diagonal(noise), dense + np.diag(noise)


def test_spatial_order_keeps_neighbors_together():
    x = np.random.default_rng(0).random((1024, 2)) * [1.0, 1000.0]
    order = spatial_order(x, leaf_size=16)
    assert np.array_equal(np.sort(order), np.arange(1024))
    # 64 equal boxes: each one an eighth or so of either range, however the axes are scaled
    extent = np.array([np.ptp(x[order[i:i + 16]], axis=0) for i in range(0, 1024, 16)]) / [1.0, 1000.0]
    assert extent.mean() < 0.2
    assert np.array_equal(spatial_order(["a", "bcd", "e"]), [0, 1, 2])
    assert np.array_equal(np.sort(spatial_order(np.ones((200, 3)), 8)), np.arange(200))


@pytest.mark.parametrize("n", [3, 7, 100, 1001])
@pytest.mark.parametrize("weights", [[1], [1, 1, 1], [1, 5, 1, 9], [100, 1, 1], [1, 1, 100], [1] * 8])
def test_strip_boundaries(n, weights):
    strips = strip_boundaries(n, weights)
    assert len(strips) == min(n, len(weights))
    assert strips[0][0] == 0 and strips[-1][1] == n
    assert all(a < b for a, b in strips)
    assert all(left[1] == right[0] for left, right in zip(strips, strips[1:]))
    if n == 1001 and weights == [1, 5, 1, 9]: assert [b - a for a, b in strips] == [63, 312, 63, 563]


@pytest.mark.parametrize("weights,rowwise,kernel", [
    ((1,), False, wendland_anisotropic_gp2Scale_default),
    ((1, 2, 1), False, wendland_anisotropic_gp2Scale_default),
    ((3, 1), True, wendland_anisotropic_gp2Scale_default),
    ((1, 1, 1, 1, 1), False, wendland_anisotropic_gp2Scale_cpu),   # returns dense blocks
])
def test_matrix_and_solve_match_dense(weights, rowwise, kernel):
    x, y, noise = _problem()
    KV, dense = _matrix(x, noise, weights, kernel, rowwise=rowwise)
    np.testing.assert_allclose(KV.toarray(), dense, atol=1e-14)
    np.testing.assert_allclose(KV.diagonal(), np.diag(dense))
    shape, nnz, trace, norm = KV.fingerprint()
    assert shape == dense.shape and nnz == np.count_nonzero(dense)
    np.testing.assert_allclose([trace, norm], [np.trace(dense), np.linalg.norm(dense)])
    exact = np.linalg.solve(dense, y)
    np.testing.assert_allclose(KV.solve(y, args={**TIGHT, "distributed_block_size": 50}), exact, rtol=1e-6, atol=1e-7)
    # one column as a vector, and more columns than one run takes
    np.testing.assert_allclose(KV.solve(y[:, 0], args=TIGHT), exact[:, 0], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(KV.solve(y, args={**TIGHT, "distributed_rhs_block": 1}), exact, rtol=1e-6, atol=1e-7)


def test_supports_far_apart_need_no_halo():
    x, y, noise = _problem()
    KV, dense = _matrix(x, noise, hps=np.array([1.0, 1e-6, 1e-6]))
    assert KV.nnz == len(x) and not len(np.concatenate(KV.strips.halos))
    X, logdet, _ = KV.solve_and_logdet(y)
    np.testing.assert_allclose(X, y / np.diag(dense)[:, None])
    np.testing.assert_allclose(logdet, np.sum(np.log(np.diag(dense))))


def test_logdet_is_unbiased_and_reports_its_variance():
    x, y, noise = _problem(n=200)
    KV, dense = _matrix(x, noise)
    exact = np.linalg.slogdet(dense)[1]
    for block_size in (5, 40, 1000):
        args = {"distributed_block_size": block_size, "random_logdet_min_num_samples": 400,
                "random_logdet_max_num_samples": 400, "distributed_logdet_tol": 1e-4}
        X, logdet, info = KV.solve_and_logdet(y, args=args)
        assert info["num_samples_used"] == 400
        assert abs(logdet - exact) < 4 * np.sqrt(info["variance"])
        assert np.sqrt(info["variance"]) < 0.01 * abs(exact)
    # the same probes in every evaluation, others with another seed
    assert KV.solve_and_logdet(y)[1] == pytest.approx(KV.solve_and_logdet(y)[1], abs=1e-9)
    assert KV.solve_and_logdet(y, args={"random_logdet_seed": 1})[1] != pytest.approx(KV.solve_and_logdet(y)[1], abs=1e-6)


def test_logdet_draws_probes_until_the_target_is_met():
    x, y, noise = _problem()
    KV, dense = _matrix(x, noise)
    args = {"random_logdet_error_atol": 3.0, "random_logdet_min_num_samples": 5, "distributed_block_size": 40}
    _, logdet, info = KV.solve_and_logdet(y, args=args)
    assert info["num_samples_used"] > 5 and 1.96 * np.sqrt(info["variance"]) <= 3.0
    assert abs(logdet - np.linalg.slogdet(dense)[1]) < 8.0
    _, _, info = KV.solve_and_logdet(y, args={**args, "random_logdet_max_num_samples": 7})
    assert info["num_samples_used"] == 7
    _, _, info = KV.solve_and_logdet(y, args={**args, "random_logdet_error_atol": 0.0,
                                             "random_logdet_max_num_samples": 12})
    assert info["num_samples_used"] == 12
    _, _, info = KV.solve_and_logdet(y, args={"random_logdet_min_num_samples": 1})
    assert info == {"variance": None, "num_samples_used": 1}


def test_quadrature_is_exact_for_a_full_lanczos_run():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    A = A @ A.T + np.eye(6)
    g = rng.integers(0, 2, 6) * 2.0 - 1.0
    r, p, alpha, beta = g.copy(), np.zeros(6), [], []
    old = np.inf
    for _ in range(6):   # textbook CG
        beta.append(r @ r / old)
        p = r + beta[-1] * p
        old = r @ r
        alpha.append(old / (p @ A @ p))
        r = r - alpha[-1] * A @ p
    values, vectors = np.linalg.eigh(A)
    assert _quadrature(alpha, beta, 6) == pytest.approx(g @ (vectors * np.log(values)) @ vectors.T @ g)


def test_warm_start_and_its_shape():
    x, y, noise = _problem()
    KV, dense = _matrix(x, noise)
    exact = np.linalg.solve(dense, y)
    np.testing.assert_allclose(KV.solve(y, x0=exact, args=TIGHT), exact, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(KV.solve(y, x0=exact[:-3], args=TIGHT), exact, rtol=1e-6, atol=1e-7)   # ignored
    np.testing.assert_allclose(KV.solve(np.zeros_like(y), x0=exact, args=TIGHT), 0.0)


def test_missed_tolerance_is_reported():
    x, y, noise = _problem()
    KV, dense = _matrix(x, noise)
    small_blocks = {"distributed_block_size": 20}
    with pytest.warns(UserWarning, match="did not reach the tolerance in 3 iterations"):
        KV.solve(y, args={**small_blocks, "sparse_cg_maxiter": 3})
    # a tolerance below rounding: restarted from the true residual, then reported
    with pytest.warns(UserWarning, match="did not reach the tolerance"):
        X = KV.solve(y, args={**small_blocks, "sparse_cg_tol": 1e-18, "sparse_cg_maxiter": None})
    np.testing.assert_allclose(X, np.linalg.solve(dense, y), rtol=1e-8)


def test_not_positive_definite():
    x, y, noise = _problem()
    KV, _ = _matrix(x, noise - 5.0)
    with pytest.raises(np.linalg.LinAlgError, match="diagonal block of K\\+V is not positive definite"):
        KV.solve(y)
    # blocks that are positive definite in a matrix that is not
    indefinite = StripCluster(None, x, lambda x1, x2, h: np.ones((len(x1), len(x2))) - 2.0 * (
        x1[:, None, 0] == x2[None, :, 0]), 3, 1000, False, [1, 1]).covariance(HPS, {}).add_diagonal(np.full(400, 1.5))
    with pytest.raises(np.linalg.LinAlgError, match="K\\+V is not positive definite"):
        indefinite.solve_and_logdet(y, args={"distributed_block_size": 1})
    with pytest.warns(UserWarning, match="did not reach the tolerance"):
        indefinite.solve(y - y.mean(axis=0), args={"distributed_block_size": 1})


def test_matrices_nobody_uses_are_dropped():
    x, y, noise = _problem()
    KV, _ = _matrix(x, noise)
    cluster = KV.strips.cluster
    strip = cluster.actors[0].strip
    KV.solve(y)
    trial = cluster.covariance(HPS * 1.1, {}).add_diagonal(noise)
    assert len(strip.matrices) == 2 and strip.K is strip.matrices[1]
    exact = np.linalg.solve(KV.toarray(), y)
    trial.solve(y)
    np.testing.assert_allclose(KV.solve(y, args=TIGHT), exact, rtol=1e-6, atol=1e-7)   # selected again
    del KV
    another = cluster.covariance(HPS, {})
    assert sorted(strip.matrices) == [2, 3] and strip.K is None
    np.testing.assert_allclose(another.add_diagonal(noise).solve(y, args=TIGHT), exact, rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="noise as a vector"): another.add_diagonal(np.eye(400))
    copied = pickle.loads(pickle.dumps(another))
    assert copied.nnz == another.nnz and copied.shape == another.shape
    with pytest.raises(RuntimeError, match="copied or unpickled"): copied.solve(y)


def test_points_that_are_not_vectors():
    words = ["a" * (i % 7 + 1) + "b" * (i // 7) for i in range(40)]

    def kernel(x1, x2, hps, args):
        lengths = [np.array([len(w) for w in x]) for x in (x1, x2)]
        same = np.array([[a == b for b in x2] for a in x1])
        return hps[0] * np.maximum(0.0, 1.0 - abs(lengths[0][:, None] - lengths[1]) / args["width"]) + same

    cluster = StripCluster(None, words, kernel, 4, 15, False, [1, 1])
    KV = cluster.covariance(np.ones(1), {"width": 3.0}).add_diagonal(np.full(40, 0.1))
    dense = kernel(words, words, np.ones(1), {"width": 3.0}) + 0.1 * np.eye(40)
    np.testing.assert_allclose(KV.toarray(), dense)
    b = np.arange(40.0)
    np.testing.assert_allclose(KV.solve(b, args=TIGHT), np.linalg.solve(dense, b), rtol=1e-6, atol=1e-7)


def _raising_kernel(x1, x2, hps):
    if hps[0] < 0: raise RuntimeError("the kernel's own error")
    return wendland_anisotropic_gp2Scale_default(x1, x2, hps)


def _release(client):  # noqa: F811
    gc.collect()
    client.run(lambda: None)


def test_gp_on_a_cluster(client):  # noqa: F811
    x, y, noise = _problem()
    x_pred = np.random.default_rng(1).random((7, 2))
    x_new, y_new, noise_new = x[:5] + 0.01, y[:5], noise[:5]
    args = {**TIGHT, "random_logdet_error_atol": 2.0, "sparse_krylov_warm_start": True}
    gp = GP(x, y, HPS, noise, kernel_function=_raising_kernel, gp2Scale=True, dask_client=client,
            gp2Scale_batch_size=100, linalg_mode="distributedCG", args=args)
    exact = GP(x, y, HPS, noise, kernel_function=wendland_anisotropic_gp2Scale_cpu)

    def compare():
        sd = np.sqrt(gp.marginal_likelihood.log_likelihood_variance())
        assert 0 < sd <= 1.0 / 1.96
        assert abs(gp.log_likelihood() - exact.log_likelihood()) < 5 * sd
        np.testing.assert_allclose(gp.posterior_mean(x_pred)["m(x)"], exact.posterior_mean(x_pred)["m(x)"], rtol=1e-6, atol=1e-7)
        for variance_only in (True, False):
            np.testing.assert_allclose(gp.posterior_covariance(x_pred, variance_only=variance_only)["v(x)"],
                                       exact.posterior_covariance(x_pred)["v(x)"], rtol=1e-6, atol=1e-7)

    # K stayed on the workers, one strip each
    assert len(gp.prior.strip_cluster.strips) == len(client.nthreads()) == 2
    compare()
    for factor in (1.01, 1.3):
        assert abs(gp.log_likelihood(HPS * factor) - exact.log_likelihood(HPS * factor)) < 3.0
    KV = gp.kv.addKV(gp.K, gp.V)
    np.testing.assert_allclose(gp.marginal_likelihood.compute_new_KVinvY(KV, gp.m), exact.kv.KVinvY, rtol=1e-6, atol=1e-7)
    with pytest.warns(UserWarning, match="dense in the number of data points"):
        np.testing.assert_allclose(gp.joint_gp_prior(x_pred)["K"], exact.joint_gp_prior(x_pred)["K"], atol=1e-12)
    with pytest.raises(Exception, match="the kernel's own error"): gp.log_likelihood(-HPS)
    compare()

    for model in (gp, exact): model.update_gp_data(x_new, y_new, noise_variances_new=noise_new, append=True)
    compare()
    for model in (gp, exact): model.set_hyperparameters(HPS * 1.1)
    compare()
    for model in (gp, exact): model.update_gp_data(x[:200], y[:200], noise_variances_new=noise[:200], append=False)
    compare()
    gp.train(hyperparameter_bounds=np.array([[0.1, 10.0], [0.1, 0.5], [0.1, 0.5]]), max_iter=3)

    copied = pickle.loads(pickle.dumps(gp))
    np.testing.assert_allclose(copied.posterior_mean(x_pred)["m(x)"], gp.posterior_mean(x_pred)["m(x)"])
    assert copied.log_likelihood() == gp.log_likelihood()
    with pytest.raises(RuntimeError, match="copied or unpickled"): copied.posterior_covariance(x_pred)
    with pytest.raises(Exception, match="gp2Scale needs a dask client"): copied.log_likelihood(HPS)
    del gp, copied, KV
    _release(client)


def test_split_kernel_on_a_cluster(client):  # noqa: F811
    x, y, noise = _problem(n=200, columns=1)
    kernel, h = SLEKernel(x, neighbors=10), np.array([1.0, 1.0, 1.0, 1.0])
    gp = GP(x, y, h, noise, kernel_function=kernel, gp2Scale=True, dask_client=client, linalg_mode="distributedCG",
            args={**TIGHT, "random_logdet_error_atol": 0.5})
    exact = GP(x, y, h, noise, kernel_function=kernel, linalg_mode="sparseLU")
    assert abs(gp.log_likelihood() - exact.log_likelihood()) < 1.0
    np.testing.assert_allclose(gp.posterior_mean(x[:5] + 0.01)["m(x)"], exact.posterior_mean(x[:5] + 0.01)["m(x)"],
                               rtol=1e-5)
    del gp
    _release(client)


def test_lost_worker_is_named():
    x, y, noise = _problem()
    with LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as cluster, Client(cluster) as own:
        gp = GP(x, y, HPS, noise, gp2Scale=True, dask_client=own, linalg_mode="distributedCG")
        os.kill(own.run(os.getpid)[gp.prior.strip_cluster.addresses[0]], signal.SIGTERM)
        with pytest.raises(Exception, match="a dask worker holding part of K was lost"):
            for _ in range(100):   # until the process is gone
                gp.log_likelihood(HPS * 1.1)
                time.sleep(0.1)


def test_needs_gp2scale():
    x, y, noise = _problem(n=20)
    with pytest.raises(ValueError, match="needs gp2Scale=True"):
        GP(x, y, HPS, noise, linalg_mode="distributedCG")


def test_pickles_from_before_the_mode():
    x, y, noise = _problem(n=20)
    gp = GP(x, y, HPS, noise)
    for part, key in ((gp.data, "distributed_solve"), (gp.prior, "strip_cluster"), (gp.kv, "distributed_logdet")):
        state = part.__getstate__()
        del state[key]
        old = object.__new__(type(part))
        old.__setstate__(state)
        assert not getattr(old, key)


def test_threads_of_a_strip_change_nothing():
    x, _, noise = _problem()
    results = []
    for threads in (1, 4):
        strip = RowStrip(x, np.arange(400), 0, 400, wendland_anisotropic_gp2Scale_default, 3, 90, False, threads)
        halo, *_ = strip.assemble(1, HPS, {})
        assert len(halo) == 0
        strip.select(1, noise)
        logdet = strip.factor(30)
        v = np.random.default_rng(0).random((400, 3))
        results.append((strip.product(v, np.empty((0, 3))), strip.precondition(v), logdet))
    for a, b in zip(*results): np.testing.assert_allclose(a, b, rtol=1e-10)
