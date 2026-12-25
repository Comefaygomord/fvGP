import contextlib
import time
from types import SimpleNamespace

import numpy as np
from .gp_dense import PAIRS_MAX_POINTS, DenseFactor, LikelihoodDerivative, PairDistances, device_engine
from .gp_lin_alg import *
from .gp_mixed import TRAINING_TOLERANCE, MixedDerivative, MixedFactor, evaluate
from loguru import logger


class GPMarginalLikelihood:
    def __init__(self,
                 data,
                 prior,
                 likelihood,
                 trainer,
                 kv):

        self.data = data
        self.prior = prior
        self.likelihood = likelihood
        self.trainer = trainer
        self.kv = kv
        # Warm-start cache for iterative training solves; written by
        # compute_new_KVinvY / compute_new_KVlogdet_KVinvY when
        # args["sparse_krylov_warm_start"] is True.
        self._warm_start_KVinvY = None
        # the last dense evaluation, kept only inside keep_last_evaluation()
        self._keep_evaluation = False
        self._last_evaluation = None
        self._evaluation_error = 0.0
        self._pairs = None   # see kernel_on_points, likewise

    ##################################################################
    @property
    def args(self):
        return self.data.args

    @property
    def x_data(self):
        return self.data.x_data

    @property
    def y_data(self):
        return self.data.y_data

    @property
    def K(self):
        return self.prior.K

    @property
    def split(self):
        return self.prior.split

    @property
    def m(self):
        return self.prior.m

    @property
    def V(self):
        return self.likelihood.V

    @property
    def gradient_per_direction(self):
        return self.data.gradient_per_direction

    @property
    def gp2Scale(self):
        return self.data.gp2Scale

    @property
    def compute_device(self):
        return self.data.compute_device

    @property
    def hyperparameters(self):
        return self.trainer.hyperparameters

    @property
    def kronecker(self):
        return self.data.kronecker

    @property
    def KVinvY(self):
        return self.kv.KVinvY

    @property
    def logdet_KV(self):
        return self.kv.logdet_KV

    @property
    def kv_mode(self):
        return self.kv.mode

    @property
    def low_rank_factor(self):
        return self.kv.low_rank_factor

    @property
    def kronecker_factor(self):
        return self.kv.kronecker_factor
    
    @property
    def Chol_factor(self):
        return self.kv.Chol_factor

    @property
    def mixed(self):
        return self.kv.mixed

    @property
    def default_kernel(self):
        return self.prior.default_kernel

    @property
    def kernel(self):
        return self.prior.kernel

    @property
    def user_kernel_grad(self):
        return self.prior.user_kernel_grad

    def hyperparameter_gradient(self, x, hyperparameters, G):
        return self.prior.hyperparameter_gradient(x, hyperparameters, G)

    def mixed_matrix(self, hyperparameters=None, V=None, K=None):
        return self.kv.mixed_matrix(hyperparameters, V, K)

    def release_mixed_factor(self):
        self.kv.release_mixed_factor()

    def _get_KVm(self):
        return self.K, self.V, self.m

    ##################################################################
    def compute_prior_covariance_matrix(self, x_data, hyperparameters):
        return self.prior.compute_prior_covariance_matrix(x_data, hyperparameters)

    def compute_low_rank_factor(self, x_data, hyperparameters):
        return self.prior.compute_low_rank_factor(x_data, hyperparameters)

    def compute_mean(self, x_data, hyperparameters):
        return self.prior.compute_mean(x_data, hyperparameters)

    def dm_dh(self, x, hyperparameters):
        return self.prior.dm_dh(x, hyperparameters)

    def calculate_V(self, x, hyperparameters):
        return self.likelihood.calculate_V(x, hyperparameters)

    def calculate_V_grad(self, x, hyperparameters, direction=None):
        return self.likelihood.calculate_V_grad(x, hyperparameters, direction=direction)

    def mean_columns(self, m):
        return self.prior.mean_columns(m)

    def kronecker_hyperparameter_gradient(self, x, hyperparameters, factor_gradients):
        return self.prior.kronecker_hyperparameter_gradient(x, hyperparameters, factor_gradients)
    ###################################################################
    def addKV(self, K, V):
        return self.kv.addKV(K, V)

    def low_rank_factorization(self, K, V):
        return self.kv.low_rank_factorization(K, V)

    def kronecker_factorization(self, factors, V):
        return self.kv.kronecker_factorization(factors, V)

    def _warm_start_enabled(self):
        return bool(self.args.get("sparse_krylov_warm_start", False))

    def _iterative_initial_guess(self, target_shape):
        """Return a warm-start ``x0`` from the cached training KVinvY if shapes match.

        Source priority: ``self._warm_start_KVinvY`` (previous training iteration's
        solution) when available, else ``self.KVinvY`` (the committed solution).
        Returns ``None`` when warm-start is disabled or no compatible cache exists.
        """
        if not self._warm_start_enabled():
            return None
        for candidate in (self._warm_start_KVinvY, self.KVinvY):
            if candidate is None:
                continue
            guess = np.asarray(candidate)
            if guess.ndim == 1:
                guess = guess.reshape(-1, 1)
            if guess.shape[0] != target_shape[0]:
                continue
            if guess.shape[1] == target_shape[1]:
                return guess
            if guess.shape[1] == 1 and target_shape[1] > 1:
                return np.repeat(guess, target_shape[1], axis=1)
        return None

    def _update_warm_start(self, KVinvY):
        if self._warm_start_enabled():
            self._warm_start_KVinvY = np.asarray(KVinvY, copy=True)

    def compute_new_KVinvY(self, KV, m, K=None, V=None):
        y_mean_shape = (self.y_data.shape[0], self.y_data.shape[1])
        x0 = self._iterative_initial_guess(y_mean_shape)
        KVinvY = self.kv.compute_new_KVinvY(KV, m, x0=x0, K=K, V=V)
        self._update_warm_start(KVinvY)
        return KVinvY

    def compute_new_KVlogdet_KVinvY(self, K, V, m, U=None):
        y_mean_shape = (self.y_data.shape[0], self.y_data.shape[1])
        x0 = self._iterative_initial_guess(y_mean_shape)
        KVinvY, KVlogdet = self.kv.compute_new_KVlogdet_KVinvY(K, V, m, x0=x0, U=U)
        self._update_warm_start(KVinvY)
        return KVinvY, KVlogdet

    ##################################################################################
    @property
    def _dense_Cholesky(self):
        """Whether an evaluation is a dense Cholesky factorization, the case gp_dense handles."""
        return self.kv_mode in ("Chol", "CholInv") and not (self.gp2Scale or self.kronecker or self.split)

    @contextlib.contextmanager
    def keep_last_evaluation(self):
        """Within this context the factorization of the last hyperparameters is kept, so that an
        optimizer asking for the gradient where it just asked for the likelihood gets it without
        computing and factoring K again. Data and ``args`` must not change meanwhile."""
        self._keep_evaluation = True
        self.release_mixed_factor()   # its place on the GPU is needed for the trial ones
        try:
            yield
        finally:
            self._keep_evaluation, self._last_evaluation, self._pairs = False, None, None

    def kernel_on_points(self):
        """What evaluates the kernel on the data at many hyperparameters: PairDistances for the default kernel on few
        points, ``on_points(x)`` of a kernel object that has it, and None for others."""
        if self._pairs is None:
            if self.default_kernel:
                if len(self.x_data) <= PAIRS_MAX_POINTS: self._pairs = PairDistances(self.x_data)
            elif hasattr(self.kernel, "on_points") and not self.user_kernel_grad:
                self._pairs = self.kernel.on_points(self.x_data)
        return self._pairs

    def _evaluate_dense(self, hyperparameters):
        """Prior mean, factor of K + V, and (K+V)^-1 (y - m) at trial hyperparameters."""
        last = self._last_evaluation
        if last is not None and np.array_equal(last.hyperparameters, hyperparameters): return last
        self._last_evaluation = last = None   # frees its N x N factor before the next one is made
        V = self.calculate_V(self.x_data, hyperparameters)
        m = self.compute_mean(self.x_data, hyperparameters)
        K, y_mean = None, self.y_data - self.mean_columns(m)
        if self.compute_device == "gpu":
            if not self.default_kernel: K = self.compute_prior_covariance_matrix(self.x_data, hyperparameters)
            matrix = self.mixed_matrix(hyperparameters, V, K)
            result = None if matrix is None else evaluate(matrix, y_mean, TRAINING_TOLERANCE)
            if result is not None: return self._keep(hyperparameters, m, *result)
        engine = device_engine(self.compute_device, self.args) if self.compute_device == "gpu" else None
        if engine is not None and self.default_kernel and isinstance(V, np.ndarray) and np.ndim(V) == 1:
            factor = DenseFactor.of_default_kernel(self.x_data, hyperparameters, V, engine, self.args)
        elif self._keep_evaluation and self.compute_device == "cpu" and \
                isinstance(V, np.ndarray) and np.ndim(V) == 1 and self.kernel_on_points() is not None:
            factor = DenseFactor(self._pairs.factor(hyperparameters, V), None, self.compute_device, self.args)
        else:
            if K is None: K = self.compute_prior_covariance_matrix(self.x_data, hyperparameters)
            if self.default_kernel and isinstance(V, np.ndarray) and np.ndim(V) == 1:
                KV = K   # made for this evaluation; a user's kernel may return a matrix it keeps
                KV[np.diag_indices(len(KV))] += V
            else: KV = self.addKV(K, V)
            if sparse.issparse(KV): KV = KV.toarray()
            factor = DenseFactor.of_matrix(KV, self.compute_device, self.args, overwrite=self.default_kernel)
        return self._keep(hyperparameters, m, factor, factor.solve(y_mean).reshape(self.y_data.shape), factor.logdet())

    def evaluation_error(self):
        """Estimated error of the last dense log-likelihood: not zero only in mixed precision on the GPU."""
        return self._evaluation_error

    def _keep(self, hyperparameters, m, factor, KVinvY, logdet):
        self._evaluation_error = factor.likelihood_error if isinstance(factor, MixedFactor) else 0.0
        evaluation = SimpleNamespace(hyperparameters=np.array(hyperparameters), m=m, factor=factor, KVinvY=KVinvY,
                                     logdet=logdet)
        if self._keep_evaluation: self._last_evaluation = evaluation
        return evaluation

    def log_likelihood(self, hyperparameters=None):
        """
        Function that computes the marginal log-likelihood

        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).
            If not provided, the covariance will not be recomputed.

        Returns
        -------
        log marginal likelihood of the data : float
        """
        logger.debug("log marginal likelihood is being evaluated")
        if hyperparameters is None:
            m = self.m
            KVinvY = self.KVinvY
            KVlogdet = self.logdet_KV
        elif self._dense_Cholesky:
            st = time.time()
            try:
                evaluation = self._evaluate_dense(hyperparameters)
                m, KVinvY, KVlogdet = evaluation.m, evaluation.KVinvY, evaluation.logdet
            except (np.linalg.LinAlgError, RuntimeError) as e:
                raise Exception(
                    f"Linear algebra failed for hyperparameters {hyperparameters}: {e}") from e
            logger.debug("   Dense likelihood computed after {} seconds.", time.time() - st)
        else:
            st = time.time()
            K = self.compute_prior_covariance_matrix(self.x_data, hyperparameters)
            logger.debug("   Prior covariance matrix computed after {} seconds.", time.time() - st)
            V = self.calculate_V(self.x_data, hyperparameters)
            logger.debug("   V computed after {} seconds.", time.time() - st)
            m = self.compute_mean(self.x_data, hyperparameters)
            logger.debug("   Prior mean computed after {} seconds.", time.time() - st)
            try:
                U = self.compute_low_rank_factor(self.x_data, hyperparameters)
                KVinvY, KVlogdet = self.compute_new_KVlogdet_KVinvY(K, V, m, U=U)
            except Exception as e:
                raise Exception(
                    f"Linear algebra failed for hyperparameters {hyperparameters}: {e}") from e
            logger.debug("   KVinvY and logdet computed after {} seconds.", time.time() - st)

        # y_data is 2-d: one column per right-hand side, each a problem of its own sharing K,
        # whose likelihoods are averaged -- or, in Kronecker mode, one (n_x, n_out) tensor
        problems = 1 if self.kronecker else self.y_data.shape[1]
        y_mean = self.y_data - self.mean_columns(m)
        assert y_mean.shape == KVinvY.shape, "(y-m).shape != KVinvY.shape in log_likelihood"+str(y_mean.shape)+" ,"+str(KVinvY.shape)
        n = y_mean.size // problems
        L = -0.5 * (np.sum(y_mean * KVinvY) / problems + KVlogdet + n * np.log(2.0 * np.pi))
        return L

    ##################################################################################
    def log_likelihood_variance(self):
        """Variance of the most recent (log) marginal-likelihood evaluation.

        In the sparse modes the log-determinant is estimated by stochastic Lanczos
        quadrature, so the marginal likelihood is a random variable rather than a
        number: evaluating it twice at the same hyperparameters gives two different
        answers. This reports how much it wobbles.

        ``L = -0.5 * (l1 + logdet + n log 2pi)``, so the log-determinant enters with a
        coefficient of -0.5 and its variance is scaled by 0.25. ``neg_log_likelihood``
        is a sign flip and has the same variance. The truncated-CG solve contributes
        additional noise through ``l1`` that is not captured here, so this is a lower
        bound on the total.

        Returns
        -------
        variance : float or None
            None for the exact modes, where the likelihood is deterministic.
        """
        v = getattr(self.kv, "last_logdet_variance", None)
        if v is None:
            return None
        return 0.25 * float(v)

    ##################################################################################
    def neg_log_likelihood(self, hyperparameters=None):
        """
        Function that computes the negative marginal log-likelihood

        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N)
            If not provided, the covariance will not be recomputed.

        Returns
        -------
        negative log marginal likelihood of the data : float
        """
        return -self.log_likelihood(hyperparameters=hyperparameters)

    ##################################################################################
    def neg_log_likelihood_gradient(self, hyperparameters=None, component=None):
        """
        Function that computes the gradient of the marginal log-likelihood.

        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).
            If not provided, the covariance will not be recomputed.
        component : int, optional
            In case many GPs are computed in parallel (2-d ``y_data``), the one whose
            likelihood is differentiated. The default, None, differentiates the likelihood
            itself, the average over all of them.

        Returns
        -------
        Gradient of the negative log marginal likelihood : np.ndarray
        """
        if self.kronecker: return self._kronecker_neg_log_likelihood_gradient(hyperparameters)
        if self.gp2Scale: raise Exception("Can't compute neg_log_likelihood_gradient for gp2Scale")
        if self.split: return self._split_neg_log_likelihood_gradient(hyperparameters, component)
        KVinvY, inverse, engine, hyperparameters = self._solution_and_inverse(hyperparameters)
        # The likelihood averages its columns (independent right-hand sides sharing K), so its
        # gradient averages theirs; `component` selects one. The trace term is the same for all.
        B = KVinvY if component is None else KVinvY[:, [component]]
        # dL/dh = 1/2 sum_ij G_ij d(K+V)_ij/dh with the same G for every h
        pairs = self._pairs if self._pairs is not None and self._pairs.evaluated_at(hyperparameters) else None
        if isinstance(inverse, MixedFactor): derivative = MixedDerivative(inverse, B)
        else: derivative = LikelihoodDerivative(inverse, B, engine, self.args, triangle=pairs is not None)
        directions = range(len(hyperparameters))
        try:
            if engine is not None and self.default_kernel:
                dL_dH = derivative.default_kernel_gradient(self.x_data, hyperparameters)
            elif pairs is not None:
                dL_dH = pairs.contraction(hyperparameters, derivative.host_G)
            else:
                dL_dH = self.hyperparameter_gradient(self.x_data, hyperparameters, derivative.host_G)
            if self.gradient_per_direction:
                noise_ders = (self.calculate_V_grad(self.x_data, hyperparameters, direction=i) for i in directions)
            else:
                noise_ders = self.calculate_V_grad(self.x_data, hyperparameters)
                assert np.ndim(noise_ders) == 2 or np.ndim(noise_ders) == 3, \
                    "noise gradient must be 2-d (diagonal per hyperparameter) or 3-d (full matrix per hyperparameter)"
                assert len(noise_ders) == len(hyperparameters), "one noise derivative per hyperparameter is needed"
            for i, noise_der in zip(directions, noise_ders):
                assert np.ndim(noise_der) == 2 or np.ndim(noise_der) == 1, \
                    "noise gradient in gradient_per_direction mode must be 1-d (diagonal) or 2-d (full matrix)"
                dL_dH[i] += derivative.noise_gradient(noise_der)
        except Exception as e:
            raise Exception(
                "The gradient evaluation dK/dh + dNoise/dh was not successful. "
                "That normally means the combination of gradient_per_direction and definition "
                "of the gradient function is wrong.") from e
        dL_dH *= 0.5

        dm_dh = self.dm_dh(self.x_data, hyperparameters)
        for i in directions:
            dm = self.mean_columns(dm_dh[i])
            dL_dm = -np.sum((dm if component is None else dm[:, [component]]) * B) / B.shape[1]
            # a hyperparameter of the mean is not one of the kernel or the noise
            if dL_dm != 0.0: dL_dH[i] = dL_dm
        return dL_dH

    def _solution_and_inverse(self, hyperparameters):
        """(K+V)^-1 (y - m), a (K+V)^-1 that may be overwritten or the MixedFactor to take it from,
        the GPU engine if that is on the device, and the hyperparameters: the current state's for None."""
        current = hyperparameters is None
        if current: hyperparameters = self.hyperparameters
        if self._dense_Cholesky:
            if current and self.mixed:
                return self.KVinvY, MixedFactor(self.mixed_matrix()), "mixed", hyperparameters
            if current:
                factor, KVinvY = DenseFactor.of_factor(self.Chol_factor, self.compute_device, self.args), self.KVinvY
            else:
                evaluation = self._evaluate_dense(hyperparameters)
                factor, KVinvY = evaluation.factor, evaluation.KVinvY
                if isinstance(factor, MixedFactor): return KVinvY, factor, "mixed", hyperparameters
            triangle = self._pairs is not None and self._pairs.evaluated_at(hyperparameters)
            return KVinvY, factor.inverse(triangle), factor.engine, hyperparameters

        if current: K, V, m = self._get_KVm()
        else:
            K = self.compute_prior_covariance_matrix(self.x_data, hyperparameters)
            V = self.calculate_V(self.x_data, hyperparameters)
            m = self.compute_mean(self.x_data, hyperparameters)
        if self.kv_mode == "low_rank":
            # Woodbury, O(N^2 r), and K + V is never formed
            factor = self.low_rank_factor if current else self.low_rank_factorization(K, V)
            KVinvY = self.KVinvY if current else \
                factor.solve(self.y_data - self.mean_columns(m)).reshape(self.y_data.shape)
            return KVinvY, np.ascontiguousarray(factor.solve(np.identity(len(KVinvY)))), None, hyperparameters
        KV = self.addKV(K, V)
        KVinvY = self.KVinvY if current else self.compute_new_KVinvY(KV, m)
        if sparse.issparse(KV): KV = KV.toarray()
        try:
            factor = DenseFactor.of_matrix(KV, self.compute_device, self.args)
            return KVinvY, factor.inverse(), factor.engine, hyperparameters
        except NonPositiveDefiniteError:   # the other modes can work with such a matrix
            return KVinvY, solve(KV, np.identity(len(KV)), args=self.args), None, hyperparameters

    def _split_neg_log_likelihood_gradient(self, hyperparameters, component):
        """Central differences of the likelihood itself, for a split kernel K = S + U U^T.

        Two likelihood evaluations per hyperparameter, each with the sparse solver, instead of
        a dense dK/dh. Only for the exact modes: a stochastic log-determinant has no usable
        differences.
        """
        if component is not None: raise NotImplementedError("component is not supported for a split kernel.")
        hyperparameters = np.array(self.hyperparameters if hyperparameters is None else hyperparameters, dtype=float)
        gradient = np.empty(len(hyperparameters))
        for i, h in enumerate(hyperparameters):
            step = 1e-5 * max(abs(h), 1e-3)
            up, down = hyperparameters.copy(), hyperparameters.copy()
            up[i], down[i] = h + step, h - step
            gradient[i] = (self.neg_log_likelihood(up) - self.neg_log_likelihood(down)) / (up[i] - down[i])
            if self.log_likelihood_variance() is not None:
                raise NotImplementedError(
                    "The gradient for a split kernel needs an exact log-determinant: use linalg_mode "
                    "'sparseLU' or 'Chol', or train with 'mcmc' or 'bo'.")
        return gradient

    def _kronecker_neg_log_likelihood_gradient(self, hyperparameters):
        """The gradient for GP(multi_task_mode='kronecker'), without ever forming K or dK/dh.

        By the product rule dK/dh is a sum of Kronecker products, one per factor that depends
        on h, with that factor replaced by its derivative. So the kernel part of dL/dh is
        sum_f <G_f, dF_f/dh>, where G_f = dL/dF_f is computed once for all hyperparameters
        (:py:meth:`fvgp.gp_lin_alg.KroneckerFactorization.factor_gradients`) and the
        contraction is left to the prior (:py:meth:`fvgp.gp_prior.GPprior.kronecker_hyperparameter_gradient`).
        The noise term uses diag((K+V)^-1).
        """
        if hyperparameters is None:
            hyperparameters = self.hyperparameters
            factors, factor, KVinvY = self.K, self.kronecker_factor, self.KVinvY
        else:
            factors = self.compute_prior_covariance_matrix(self.x_data, hyperparameters)
            V = self.calculate_V(self.x_data, hyperparameters)
            m = self.compute_mean(self.x_data, hyperparameters)
            factor = self.kronecker_factorization(factors, V)
            KVinvY = factor.solve(self.y_data - self.mean_columns(m))
        n_x = len(KVinvY)
        kernel_gradient = self.kronecker_hyperparameter_gradient(
            self.x_data, hyperparameters, factor.factor_gradients(factors, KVinvY))
        dm_dh = self.dm_dh(self.x_data, hyperparameters)
        if not self.gradient_per_direction: noise_der = self.calculate_V_grad(self.x_data, hyperparameters)
        diag_inverse = None
        gradient = np.zeros(len(hyperparameters))
        for i in range(len(hyperparameters)):
            gradient[i] = -np.sum(self.mean_columns(dm_dh[i]) * KVinvY)
            # as in the dense gradient: mean and kernel/noise hyperparameters are disjoint
            if gradient[i] != 0.0: continue
            gradient[i] = -kernel_gradient[i]
            dV = self.calculate_V_grad(self.x_data, hyperparameters, direction=i) if self.gradient_per_direction \
                else noise_der[i]
            dV = np.reshape(dV, (n_x, 1))   # one derivative per input, the same for every output
            if np.any(dV):
                if diag_inverse is None: diag_inverse = factor.diag_inverse().reshape(n_x, -1)
                gradient[i] -= 0.5 * (np.sum(dV * KVinvY ** 2) - np.sum(dV * diag_inverse))
        return gradient

    ##################################################################################
    def neg_log_likelihood_hessian(self, hyperparameters=None):
        """
        Function that computes the Hessian of the marginal log-likelihood.
        It does so by a first-order approximation of the exact gradient.

        Parameters
        ----------
        hyperparameters : np.ndarray
            Vector of hyperparameters of shape (N).
            If not provided, the covariance will not be recomputed.

        Returns
        -------
        Hessian of the negative log marginal likelihood : np.ndarray
        """
        ##implemented as first-order approximation
        len_hyperparameters = len(hyperparameters)
        d2L_dmdh = np.zeros((len_hyperparameters, len_hyperparameters))
        epsilon = 1e-6
        grad_at_hps = self.neg_log_likelihood_gradient(hyperparameters=hyperparameters)
        for i in range(len_hyperparameters):
            hps_temp = np.array(hyperparameters)
            hps_temp[i] = hps_temp[i] + epsilon
            d2L_dmdh[i, i:] = ((self.neg_log_likelihood_gradient(hyperparameters=hps_temp) - grad_at_hps) / epsilon)[i:]
        return d2L_dmdh + d2L_dmdh.T - np.diag(np.diag(d2L_dmdh))

    def test_log_likelihood_gradient(self, hyperparameters, epsilon=1e-6):
        """
        Compare the finite-difference and analytical gradients of the log-likelihood.

        Parameters
        ----------
        hyperparameters : np.ndarray
            Vector of hyperparameters of shape (N).
        epsilon : float, optional
            Step size for the finite-difference approximation. Default is 1e-6.

        Returns
        -------
        fd_gradient : np.ndarray
            Finite-difference gradient of shape (N,).
        analytical_gradient : np.ndarray
            Analytical gradient of shape (N,).
        """
        thps = np.array(hyperparameters)
        grad = np.empty((len(thps)))
        eps = epsilon
        for i in range(len(thps)):
            thps_aux = np.array(thps)
            thps_aux[i] = thps_aux[i] + eps
            grad[i] = (self.log_likelihood(hyperparameters=thps_aux) - self.log_likelihood(hyperparameters=thps)) / eps
        analytical = -self.neg_log_likelihood_gradient(hyperparameters=thps)
        return grad, analytical

    #########################################################################################################
    ##################LVM####################################################################################
    #########################################################################################################
    #########################################################################################################
    def __getstate__(self):
        state = dict(
            data=self.data,
            prior=self.prior,
            likelihood=self.likelihood,
            trainer=self.trainer,
            kv=self.kv,
            _warm_start_KVinvY=self._warm_start_KVinvY,
        )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_warm_start_KVinvY" not in self.__dict__:
            self._warm_start_KVinvY = None
        self._keep_evaluation, self._last_evaluation, self._pairs = False, None, None
        self._evaluation_error = 0.0


