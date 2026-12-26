import warnings
import numpy as np
from loguru import logger
from scipy.optimize import differential_evolution
from hgdl.hgdl import HGDL
from scipy.optimize import minimize
from . import quasi_newton
from .gp_mcmc import *
from .gp_actor import _LocalActor, _MCMCActor, _AdamActor, _BOActor, AsyncOptimizer
from .gp_bo import bayesian_optimize
warnings.simplefilter("once", UserWarning)


SCREENING_ITERATIONS = 15       # of the further starts of a local optimization, before the best one goes on


class GPtraining:
    def __init__(self, data, hyperparameters):
        self.mcmc_info = None
        self.bo_info = None
        self.data = data
        self.hyperparameters = hyperparameters

    @property
    def args(self):
        return self.data.args

    @property
    def gp2Scale(self):
        return self.data.gp2Scale

    def train(self,
              objective_function=None,
              objective_function_gradient=None,
              objective_function_hessian=None,
              hyperparameter_bounds=None,
              init_hyperparameters=None,
              method="global",
              pop_size=20,
              tolerance=0.0001,
              max_iter=120,
              local_optimizer="L-BFGS-B",
              global_optimizer="genetic",
              constraints=(),
              mcmc_prior=None,
              mcmc_prop_distrs="normal",
              mcmc_args={},
              mcmc_burn_in=0.5,
              mcmc_break_condition="default",
              mcmc_seed=None,
              mcmc_log_scale="auto",
              n_restarts=5,
              local_log_scale=False,
              objective_error=None,
              further_starts=(),
              details=None,
              bo_args=None,
              dask_client=None,
              info=False):

        """
        This function finds the maximum of the log marginal likelihood and therefore trains the GP (synchronously).
        This can be done on a remote cluster/computer by specifying the method to be 'hgdl' and
        providing a dask client. However, in that case fvgp.GP.hgdl_async() is preferred.
        The GP prior will automatically be updated with the new hyperparameters after the training.
        """
        if not self._in_bounds(init_hyperparameters, hyperparameter_bounds):
            raise Exception("Starting positions outside of optimization bounds.", init_hyperparameters, hyperparameter_bounds)

        ############################
        ####global optimization:##
        ############################
        if method == "global":
            logger.debug(
                "fvGP is performing a global differential evolution algorithm to find the optimal hyperparameters.")
            logger.debug("maximum number of iterations: {}", max_iter)
            logger.debug("termination tolerance: {}", tolerance)
            logger.debug("bounds: {}", hyperparameter_bounds)
            res = differential_evolution(
                objective_function,
                hyperparameter_bounds,
                maxiter=max_iter,
                popsize=pop_size,
                tol=tolerance,
                disp=info,
                polish=False,
                x0=init_hyperparameters.reshape(1, -1),
                constraints=constraints,
                workers=1,
            )
            hyperparameters = np.array(res["x"])
            logger.debug(f"fvGP found hyperparameters {hyperparameters} with objective function eval {res['fun']} \
            via global optimization")
        ############################
        ####local optimization:#####
        ############################
        elif method == "local":
            logger.debug("fvGP is performing a local update of the hyper parameters.")
            logger.debug("starting hyperparameters: {}", init_hyperparameters)
            logger.debug("Attempting a BFGS optimization.")
            logger.debug("maximum number of iterations: {}", max_iter)
            logger.debug("termination tolerance: {}", tolerance)
            logger.debug("bounds: {}", hyperparameter_bounds)
            hyperparameters, _ = self.local_optimize(
                objective_function,
                objective_function_gradient,
                objective_function_hessian,
                hyperparameter_bounds,
                init_hyperparameters,
                n_restarts=n_restarts,
                local_optimizer=local_optimizer,
                tolerance=tolerance,
                max_iter=max_iter,
                constraints=constraints,
                log_scale=local_log_scale,
                objective_error=objective_error,
                further_starts=further_starts,
                details=details,
                info=info)
        ############################
        ####hybrid optimization:####
        ############################
        elif method == "hgdl":
            logger.debug("fvGP submitted HGDL optimization")
            logger.debug("starting hyperparameters: {}", init_hyperparameters)
            logger.debug('bounds are {}', hyperparameter_bounds)

            opt_obj = HGDL(objective_function,
                           objective_function_gradient,
                           hyperparameter_bounds,
                           hess=objective_function_hessian,
                           local_optimizer=local_optimizer,
                           global_optimizer=global_optimizer,
                           num_epochs=max_iter,
                           constraints=constraints,
                           info=info)

            try:
                opt_obj.optimize(dask_client=dask_client, x0=init_hyperparameters.reshape(1, -1))
                try:
                    hyperparameters = opt_obj.get_final()[0]["x"]
                except Exception as ex:
                    raise Exception("Something has gone wrong with the objective function evaluation.") from ex
            finally:
                # without a client HGDL starts its own local cluster; close it, a user's client stays open
                if dask_client is None and opt_obj.client is not None:
                    opt_obj.kill_client()

        elif method == "mcmc":
            logger.debug("MCMC started in fvGP")
            logger.debug('bounds are {}', hyperparameter_bounds)

            def prior_function(theta, bounds, args):
                if self._in_bounds(theta, bounds): return 0.
                else: return -np.inf

            def likelihood_func(hps, args):
                return objective_function(hps)
    
            if mcmc_prior is not None: prior_function = mcmc_prior

            myMCMC = gpMCMC(likelihood_func, prior_function=prior_function, proposal_distributions=mcmc_prop_distrs,
                            bounds=hyperparameter_bounds, args=mcmc_args, log_scale=mcmc_log_scale)
            res = myMCMC.run_mcmc(x0=init_hyperparameters, n_updates=max_iter, info=info,
                                  break_condition=mcmc_break_condition, burn_in=mcmc_burn_in,
                                  rng=mcmc_seed)
            hyperparameters = res["median(x)"]
            self.mcmc_info = res
        elif method == "adam":
            # every 10 rather than every step: max_iter here is an optimizer-iteration
            # count that routinely runs to thousands, unlike `bo` where each iteration
            # is one expensive objective evaluation. Same cadence as mcmc.
            adam_progress = None
            if info:
                def adam_progress(theta, fval, grad, iteration):
                    # first iteration too, so a short run still reports something
                    if iteration % 10 == 0 or iteration == 1:
                        print(f"fvGP adam iteration {iteration} out of {max_iter}: "
                              f"f(x)= {float(fval)}, |grad|= {float(np.linalg.norm(grad))}")
            hyperparameters, history = self.adam_optimize(objective_function,
                                                          objective_function_gradient,
                                                          init_hyperparameters, max_iter=max_iter,
                                                          callback=adam_progress)
        ############################
        ####Bayesian optimization:##
        ############################
        elif method == "bo":
            logger.debug("fvGP is Bayesian-optimizing the hyperparameters.")
            logger.debug("evaluation budget: {}", max_iter)
            logger.debug("bounds: {}", hyperparameter_bounds)
            hyperparameters, self.bo_info = bayesian_optimize(
                objective_function,
                hyperparameter_bounds,
                init_hyperparameters,
                max_iter=max_iter,
                bo_args=bo_args,
                info=info)
        elif callable(method): hyperparameters = method(self)
        else: raise ValueError("No optimization mode specified in fvGP")
        assert isinstance(hyperparameters, np.ndarray) and np.ndim(hyperparameters) == 1, \
            "Optimizer returned invalid hyperparameters: " + str(hyperparameters)
        return hyperparameters
    
    def train_async(self,
              dask_client,
              objective_function=None,
              objective_function_gradient=None,
              objective_function_hessian=None,
              hyperparameter_bounds=None,
              init_hyperparameters=None,
              method="global",
              pop_size=20,
              tolerance=0.0001,
              max_iter=120,
              local_optimizer="L-BFGS-B",
              global_optimizer="genetic",
              constraints=(),
              mcmc_prior=None,
              mcmc_prop_distrs="normal",
              mcmc_args={},
              mcmc_burn_in=0.5,
              mcmc_break_condition="default",
              mcmc_seed=None,
              mcmc_log_scale="auto",
              n_restarts=5,
              bo_args=None,
              info=False):

        """
        Submit an asynchronous training run and return an optimizer proxy.

        Supports ``method='local'``, ``'hgdl'``, ``'mcmc'``, ``'adam'``, and ``'bo'``. The returned
        object can be polled with ``get_latest()`` and stopped with ``stop()``.
        Pass the returned object to ``GP.update_hyperparameters()`` to pull the
        latest result into the GP.
        """
        assert method in ("local", "hgdl", "mcmc", "adam", "bo"), \
            "Asynchronous training only supported for local, hgdl, mcmc, adam, bo; got method=" + str(method)
        if method == 'local':
            opt_obj = self.local_async(
                objective_function=objective_function,
                objective_function_gradient=objective_function_gradient,
                objective_function_hessian=objective_function_hessian,
                hyperparameter_bounds=hyperparameter_bounds,
                init_hyperparameters=init_hyperparameters,
                n_restarts=n_restarts,
                local_optimizer=local_optimizer,
                tolerance=tolerance,
                max_iter=max_iter,
                constraints=constraints,
                info=info,
                dask_client=dask_client,
            )
        elif method == 'hgdl':
            opt_obj = self.hgdl_async(
                objective_function=objective_function,
                objective_function_gradient=objective_function_gradient,
                objective_function_hessian=objective_function_hessian,
                hyperparameter_bounds=hyperparameter_bounds,
                init_hyperparameters=init_hyperparameters,
                max_iter=max_iter,
                local_optimizer=local_optimizer,
                global_optimizer=global_optimizer,
                constraints=constraints,
                info=info,
                dask_client=dask_client,
            )
        elif method == 'mcmc':
            opt_obj = self.mcmc_async(
                objective_function=objective_function,
                hyperparameter_bounds=hyperparameter_bounds,
                mcmc_prior=mcmc_prior,
                mcmc_prop_distrs=mcmc_prop_distrs,
                init_hyperparameters=init_hyperparameters,
                max_iter=max_iter,
                info=info,
                mcmc_args=mcmc_args,
                dask_client=dask_client,
                mcmc_burn_in=mcmc_burn_in,
                mcmc_break_condition=mcmc_break_condition,
                mcmc_seed=mcmc_seed,
                mcmc_log_scale=mcmc_log_scale,
            )
        elif method == 'adam':
            opt_obj = self.adam_async(
                objective_function=objective_function,
                objective_function_gradient=objective_function_gradient,
                init_hyperparameters=init_hyperparameters,
                max_iter=max_iter,
                dask_client=dask_client,
            )
        elif method == 'bo':
            opt_obj = self.bo_async(
                objective_function=objective_function,
                hyperparameter_bounds=hyperparameter_bounds,
                init_hyperparameters=init_hyperparameters,
                max_iter=max_iter,
                bo_args=bo_args,
                info=info,
                dask_client=dask_client,
            )
        return opt_obj

    ##################################################################################
    def hgdl_async(self,
                   objective_function=None,
                   objective_function_gradient=None,
                   objective_function_hessian=None,
                   hyperparameter_bounds=None,
                   init_hyperparameters=None,
                   max_iter=10000,
                   local_optimizer="L-BFGS-B",
                   global_optimizer="genetic",
                   constraints=(),
                   info=False,
                   dask_client=None):
        """
        This function asynchronously finds the maximum of the log marginal likelihood and therefore trains the GP.
        This can be done on a remote cluster/computer by
        providing a dask client. This function submits the training and returns
        an object which can be given to :py:meth:`fvgp.GP.update_hyperparameters`,
        which will automatically update the GP prior with the new hyperparameters.
        """

        opt_obj = self._optimize_log_likelihood_async(
            objective_function,
            objective_function_gradient,
            objective_function_hessian,
            init_hyperparameters,
            hyperparameter_bounds,
            max_iter,
            constraints,
            local_optimizer,
            global_optimizer,
            info,
            dask_client)
        return opt_obj

    ##################################################################################
    def local_async(self,
                    objective_function,
                    objective_function_gradient,
                    objective_function_hessian,
                    hyperparameter_bounds,
                    init_hyperparameters,
                    n_restarts=5,
                    local_optimizer="L-BFGS-B",
                    tolerance=0.0001,
                    max_iter=120,
                    constraints=(),
                    info=False,
                    dask_client=None):
        """
        Submit an asynchronous multi-start local optimization to a Dask worker and return an
        :py:class:`AsyncOptimizer` proxy.

        The same run as synchronous ``method='local'`` (see :py:meth:`local_optimize`), in
        a background thread on one worker. Polling returns the best hyperparameters
        evaluated so far, over all starts. Unlike ``hgdl``, which distributes its local
        runs over the cluster, this occupies a single worker.

        Parameters
        ----------
        objective_function : callable
            Negative log marginal likelihood ``f(hps) -> float``, MINIMIZED.
        objective_function_gradient, objective_function_hessian : callable
            Its gradient and Hessian, as for :py:func:`scipy.optimize.minimize`.
        hyperparameter_bounds : np.ndarray
            Bounds of shape (N, 2).
        init_hyperparameters : np.ndarray
            The first starting point, shape (N,).
        n_restarts, local_optimizer, tolerance, max_iter, constraints, info :
            As for :py:meth:`fvgp.GP.train`.
        dask_client : distributed.Client
            Dask client used to host the actor on a worker.

        Returns
        -------
        opt_obj : AsyncOptimizer
            Proxy with ``get_latest()`` and ``stop()`` methods.
        """
        actor_future = dask_client.submit(
            _LocalActor,
            objective_function,
            objective_function_gradient,
            objective_function_hessian,
            hyperparameter_bounds,
            init_hyperparameters,
            n_restarts,
            local_optimizer,
            tolerance,
            max_iter,
            constraints,
            info,
            actor=True,
        )
        actor = actor_future.result()
        actor.start()
        return AsyncOptimizer(actor)

    ##################################################################################
    def mcmc_async(self,
                   objective_function,
                   hyperparameter_bounds,
                   mcmc_prior,
                   mcmc_prop_distrs,
                   init_hyperparameters,
                   max_iter,
                   info,
                   mcmc_args,
                   dask_client=None,
                   mcmc_burn_in=0.5,
                   mcmc_break_condition="default",
                   mcmc_seed=None,
                   mcmc_log_scale="auto"):
        """
        Submit an asynchronous MCMC run to a Dask worker and return an :py:class:`AsyncOptimizer` proxy.

        Parameters
        ----------
        objective_function : callable
            Log-likelihood function ``f(hps) -> float``.
        hyperparameter_bounds : np.ndarray
            Bounds of shape (N, 2).
        mcmc_prior : callable or None
            Optional prior function ``p(hps) -> float``. If None, a uniform prior.
        mcmc_prop_distrs : list of callables or str
            A list of functions that define the proposal distributions for the MCMC sampler. 
            Each function should have the form f(x, para, obj) and return a vector of the same shape as x.
            See :py:class:`fvgp.gp_mcmc.ProposalDistribution` in the documentation.
        init_hyperparameters : np.ndarray
            Starting hyperparameters of shape (N,).
        max_iter : int
            Maximum number of MCMC steps. Default is 10000.
        info : bool
            Print progress every 10 iterations. Default is False.
        mcmc_args : dict
            A dictionary of additional arguments for the MCMC sampler. The default is an empty dictionary.
        dask_client : distributed.Client
            Dask client used to host the actor on a worker.
        mcmc_burn_in, mcmc_break_condition, mcmc_seed, mcmc_log_scale :
            As for :py:meth:`fvgp.GP.train`. The run also ends on ``stop()``.

        Returns
        -------
        opt_obj : AsyncOptimizer
            Proxy with ``get_latest()`` and ``stop()`` methods.
        """

        def prior_function(theta, bounds, args):  # pragma: no cover - runs on a dask worker
            if self._in_bounds(theta, bounds): return 0.
            else: return -np.inf

        def likelihood_func(hps, args):  # pragma: no cover - runs on a dask worker
            return objective_function(hps)

        if mcmc_prior is not None: prior_function = mcmc_prior

        actor_future = dask_client.submit(
            _MCMCActor,
            likelihood_func,
            hyperparameter_bounds,
            prior_function,
            mcmc_prop_distrs,
            mcmc_args,
            init_hyperparameters,
            max_iter,
            info,
            mcmc_burn_in,
            mcmc_break_condition,
            mcmc_seed,
            mcmc_log_scale,
            actor=True,
        )
        actor = actor_future.result()
        actor.start()
        return AsyncOptimizer(actor)

    ##################################################################################
    def adam_async(self,
                   objective_function,
                   objective_function_gradient,
                   init_hyperparameters,
                   max_iter=1000,
                   dask_client=None):
        """
        Submit an asynchronous Adam run to a Dask worker and return an :py:class:`AsyncOptimizer` proxy.

        Parameters
        ----------
        objective_function : callable
            Negative log-likelihood ``f(hps) -> float``.
        objective_function_gradient : callable
            Gradient ``g(hps) -> np.ndarray`` of shape (N,).
        init_hyperparameters : np.ndarray
            Starting hyperparameters of shape (N,).
        max_iter : int, optional
            Maximum number of Adam steps. Default is 1000.
        dask_client : distributed.Client
            Dask client used to host the actor on a worker.

        Returns
        -------
        opt_obj : AsyncOptimizer
            Proxy with ``get_latest()`` and ``stop()`` methods.
        """
        actor_future = dask_client.submit(
            _AdamActor,
            objective_function,
            objective_function_gradient,
            init_hyperparameters,
            1e-2,    # lr
            0.9,     # beta1
            0.999,   # beta2
            1e-8,    # eps
            max_iter,
            1e-6,    # tol
            actor=True,
        )
        actor = actor_future.result()
        actor.start()
        return AsyncOptimizer(actor)

    ##################################################################################
    def bo_async(self,
                 objective_function,
                 hyperparameter_bounds,
                 init_hyperparameters,
                 max_iter=50,
                 bo_args=None,
                 info=False,
                 dask_client=None):
        """
        Submit an asynchronous Bayesian-optimization run to a Dask worker and return an
        :py:class:`AsyncOptimizer` proxy.

        Because every objective evaluation is an expensive likelihood, running this
        asynchronously lets the caller keep using the GP with the best hyperparameters
        found so far while the search continues on a worker.

        Parameters
        ----------
        objective_function : callable
            Negative log marginal likelihood ``f(hps) -> float``, MINIMIZED.
        hyperparameter_bounds : np.ndarray
            Bounds of shape (N, 2).
        init_hyperparameters : np.ndarray
            Starting hyperparameters of shape (N,), used to warm-start the design.
        max_iter : int, optional
            Budget in objective evaluations. Default is 50.
        bo_args : dict, optional
            Inner-BO settings; see :py:func:`fvgp.gp_bo.bayesian_optimize`.
        info : bool, optional
            Log progress each iteration. Default is False.
        dask_client : distributed.Client
            Dask client used to host the actor on a worker.

        Returns
        -------
        opt_obj : AsyncOptimizer
            Proxy with ``get_latest()`` and ``stop()`` methods.
        """
        actor_future = dask_client.submit(
            _BOActor,
            objective_function,
            hyperparameter_bounds,
            init_hyperparameters,
            max_iter,
            bo_args,
            info,
            actor=True,
        )
        actor = actor_future.result()
        actor.start()
        return AsyncOptimizer(actor)

    ##################################################################################
    @staticmethod
    def stop_training(opt_obj):
        """
        Stop an asynchronous training run, leaving the Dask client alive.

        Parameters
        ----------
        opt_obj : object
            Object returned by :py:meth:`train_async`.
        """
        try:
            opt_obj.cancel_tasks()
            logger.debug("fvGP successfully canceled the current training.")
        except Exception:
            warnings.warn("No asynchronous training to be canceled in fvGP, \
            no training is running.", UserWarning, stacklevel=2)

    ###################################################################################
    @staticmethod
    def kill_client(opt_obj):
        """
        Stop an asynchronous training run and shut down its Dask client.

        Parameters
        ----------
        opt_obj : object
            Object returned by :py:meth:`train_async`.
        """

        try:
            opt_obj.kill_client()
            logger.debug("fvGP successfully killed the training.")
        except Exception:
            warnings.warn("No asynchronous training to be killed, no training is running.", UserWarning, stacklevel=2)

    def update_hyperparameters(self, opt_obj):
        """
        Pull the latest hyperparameters from a running asynchronous optimizer.

        Parameters
        ----------
        opt_obj : object
            Object returned by :py:meth:`train_async` (HGDL, MCMC, or Adam).

        Returns
        -------
        hyperparameters : np.ndarray
            The latest hyperparameter vector from the running optimizer.
        """
        try:
            opt_list = opt_obj.get_latest()
        except Exception as err:   # pragma: no cover
            logger.debug("      The optimizer object could not be queried")
            logger.debug("      That probably means you are not optimizing the hyperparameters asynchronously")
            logger.info("       Hyperparameter update failed with ERROR: " + str(err))
            return self.hyperparameters
        if len(opt_list) == 0:   # pragma: no cover
            logger.debug("      The list of optima had len=0., No update.")
            warnings.warn("Hyperparameter update not successful len(optima list) = 0", UserWarning, stacklevel=2)
            return self.hyperparameters
        else:   # pragma: no cover
            if isinstance(opt_list, list):
                updated_hyperparameters = opt_list[0]["x"]
            elif isinstance(opt_list, dict):
                if "median(x)" in opt_list: updated_hyperparameters = opt_list["median(x)"]
                elif "x" in opt_list: updated_hyperparameters = opt_list["x"]
                else: raise Exception("Reading the `updated_hyperparameters` was not successful", opt_list)
            else: raise Exception("Reading the `updated_hyperparameters` was not successful", opt_list)
            assert isinstance(updated_hyperparameters, np.ndarray) and np.ndim(updated_hyperparameters) == 1, \
                "async optimizer returned invalid hyperparameters: " + str(updated_hyperparameters)
            #self.hyperparameters = updated_hyperparameters #not needed I believe.
            return updated_hyperparameters

    def _optimize_log_likelihood_async(self,
                                       objective_function,
                                       objective_function_gradient,
                                       objective_function_hessian,
                                       starting_hps,
                                       hp_bounds,
                                       max_iter,
                                       constraints,
                                       local_optimizer,
                                       global_optimizer,
                                       info,
                                       dask_client):

        logger.debug("fvGP hyperparameter tuning in progress. Old hyperparameters: {}", starting_hps)
        if not self._in_bounds(starting_hps, hp_bounds):
            raise Exception("Starting positions outside of optimization bounds.")

        opt_obj = HGDL(objective_function,
                       objective_function_gradient,
                       hp_bounds,
                       hess=objective_function_hessian,
                       local_optimizer=local_optimizer,
                       global_optimizer=global_optimizer,
                       num_epochs=max_iter,
                       constraints=constraints,
                       info=info)

        logger.debug("HGDL successfully initialized. Calling optimize()")
        opt_obj.optimize(dask_client=dask_client, x0=np.array(starting_hps).reshape(1, -1))
        logger.debug("optimize() called")
        return opt_obj

    @staticmethod
    def local_optimize(objective_function,
                       objective_function_gradient,
                       objective_function_hessian,
                       hyperparameter_bounds,
                       init_hyperparameters,
                       n_restarts=5,
                       local_optimizer="L-BFGS-B",
                       tolerance=0.0001,
                       max_iter=120,
                       constraints=(),
                       log_scale=False,
                       objective_error=None,
                       info=False,
                       callback=None,
                       early_stop=None,
                       further_starts=(),
                       details=None):
        """Local optimization from ``n_restarts`` starting points, keeping the best: ``method='local'``.

        ``further_starts`` are starting points that take the place of random ones.

        Shared by the synchronous run and the asynchronous actor. ``callback(x, f, start,
        iteration)`` is called after every iteration; ``early_stop()`` returning True ends
        the run there, through scipy's ``StopIteration`` (optimizers that do not honor it
        stop before the next start instead). Returns the best ``(x, f(x))``.

        ``log_scale`` (see :py:func:`fvgp.gp_mcmc.resolve_log_scale`) optimizes over the
        logarithm of those hyperparameters: the same optima in better-scaled coordinates.
        For optimizers that need no Hessian, and without constraints.

        Without it, ``L-BFGS-B`` without constraints goes on from the best result, once, in these
        coordinates (all of them, if possible). The starts end when an iteration improves the
        objective by less than the *fraction* ``tolerance`` -- 0.05 for a log-likelihood of 500 --
        which, along a badly scaled hyperparameter, can be far from the optimum. Logarithmic
        coordinates from the start would be faster, but their first long step can end in a poor
        optimum, such as the one that takes everything for noise.

        In logarithmic coordinates the gradient is the change of the objective per relative change of
        a hyperparameter, whatever its unit. So ``L-BFGS-B`` stops there when no entry exceeds ``100 *
        tolerance`` (``tolerance`` if a hyperparameter is not on that scale), or when an iteration improves
        the objective by less than the fraction ``1e-5 * tolerance``.

        ``details``, for synchronous runs, says that the objective is a negative log-likelihood, where a change of 0.01 means
        nothing whatever its value. It is a dictionary, and ``details["curvature"]`` is set to the curvature at the result, in logarithmic
        coordinates. Then the last run is that of :py:func:`climb`, with a third of the evaluations, and as it finishes the
        work, every start after the first gets ``SCREENING_ITERATIONS`` iterations at first, and more only if that made it the best.

        ``objective_error()``, if given, is the numerical error of the last value of the objective. There
        the run also ends once an iteration improves the objective by less than ``10`` times that: the line
        searches after it would compare rounding errors, 20 evaluations each.
        """
        stop = dict(tol=tolerance, options={"maxiter": max_iter})
        logged = resolve_log_scale(log_scale, hyperparameter_bounds)
        if logged is not None:
            gradient, bounds = objective_function_gradient, hyperparameter_bounds

            def to_theta(u):
                theta = np.array(u, dtype=float)
                theta[logged] = np.exp(theta[logged])
                return np.clip(theta, bounds[:, 0], bounds[:, 1])   # exp(log(b)) can miss b by one digit

            def to_u(theta):
                u = np.array(theta, dtype=float)
                u[logged] = np.log(u[logged])
                return u

            def gradient_u(u):
                theta = to_theta(u)
                return np.where(logged, theta, 1.0) * gradient(theta)

            if local_optimizer == "L-BFGS-B":
                stop = dict(options={"maxiter": max_iter, "ftol": 1e-5 * tolerance,
                                     "gtol": 100. * tolerance if np.all(logged) else tolerance})
        # A single local run is not reliable: on an 11-hyperparameter GP, 17 of 20 runs
        # from uniformly drawn starts stopped on a near-flat plateau (large length scales)
        # with a test error 6-10x too high. So the run is repeated from n_restarts - 1
        # further starts and the best result kept. They are drawn log-uniformly where the
        # bounds are positive and span a decade (the MCMC's log-scale rule), uniformly
        # elsewhere: log-uniform starts cover all scales, and cut those failures to 7 of 20.
        starts = [np.asarray(init_hyperparameters, dtype=float)] + \
            [np.clip(start, hyperparameter_bounds[:, 0], hyperparameter_bounds[:, 1]) for start in further_starts]
        wide = resolve_log_scale("auto", hyperparameter_bounds)
        for _ in range(max(1, int(n_restarts)) - len(starts)):
            start = np.random.uniform(hyperparameter_bounds[:, 0], hyperparameter_bounds[:, 1])
            if wide is not None:
                start[wide] = np.exp(np.random.uniform(np.log(hyperparameter_bounds[wide, 0]),
                                                       np.log(hyperparameter_bounds[wide, 1])))
            starts.append(start)
        finish_by_climbing = details is not None and logged is None and local_optimizer == "L-BFGS-B" and \
            not constraints and wide is not None and bool(np.all(wide))
        best = None
        for k, start in enumerate(starts):
            # the first start always runs, so there is a result however early the stop
            if k > 0 and early_stop is not None and early_stop(): break
            progress = None
            until_error = objective_error is not None and logged is not None
            if info or callback is not None or early_stop is not None or until_error:
                if info: print(f"fvGP local optimization, start {k + 1} of {len(starts)}")
                _local_state = {"i": 0, "f": np.inf}

                # `info` has to print, not log: fvgp/__init__.py disables the loguru
                # logger, so logger.debug is invisible unless the user re-enables it.
                # The parameter must be named `intermediate_result` -- that is how scipy
                # decides to hand over an OptimizeResult, which carries the objective
                # value already computed, so reporting costs no extra evaluations.
                def progress(intermediate_result):
                    _local_state["i"] += 1
                    if info:
                        print(f"fvGP local iteration {_local_state['i']}: "
                              f"f(x)= {float(intermediate_result.fun)}")
                    if callback is not None:
                        x = intermediate_result.x
                        callback(x if logged is None else to_theta(x), float(intermediate_result.fun),
                                 k, _local_state["i"])
                    if early_stop is not None and early_stop(): raise StopIteration
                    if until_error:
                        improvement = _local_state["f"] - float(intermediate_result.fun)
                        _local_state["f"] = float(intermediate_result.fun)
                        if improvement < 10. * objective_error(): raise StopIteration
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if logged is None:
                    problem = dict(fun=objective_function, x0=start, jac=objective_function_gradient,
                                   hess=objective_function_hessian, bounds=hyperparameter_bounds)
                else:
                    problem = dict(fun=lambda u: objective_function(to_theta(u)), x0=to_u(start), jac=gradient_u,
                                   bounds=np.stack([to_u(b) for b in bounds.T], axis=1))
                def run(problem, options):
                    return minimize(**problem, method=local_optimizer, callback=progress, constraints=constraints,
                                    **options)
                if finish_by_climbing and k > 0:
                    screening = min(SCREENING_ITERATIONS, max_iter)
                    OptimumEvaluation = run(problem, dict(tol=tolerance, options={"maxiter": screening}))
                    if OptimumEvaluation["fun"] < best["fun"] and OptimumEvaluation["nit"] >= screening:
                        OptimumEvaluation = run({**problem, "x0": OptimumEvaluation["x"]}, stop)
                else: OptimumEvaluation = run(problem, stop)
            if logged is not None: OptimumEvaluation["x"] = to_theta(OptimumEvaluation["x"])
            if OptimumEvaluation["success"]:
                logger.debug(f"fvGP local optimization successfully concluded with result: "
                             f"{OptimumEvaluation['fun']} at {OptimumEvaluation['x']}")
            else:
                logger.debug("fvGP local optimization not successful.")
            if best is None or OptimumEvaluation["fun"] < best["fun"]:
                best = OptimumEvaluation
        x, f = best["x"], float(best["fun"])
        if finish_by_climbing:
            if info: print("fvGP local optimization, continuing from the best result")
            x, f, details["curvature"] = GPtraining.climb(
                objective_function, objective_function_gradient, hyperparameter_bounds, x, tolerance=tolerance,
                max_iter=max_iter, info=info, objective_error=objective_error)
            return x, f
        polish = local_optimizer == "L-BFGS-B" and not constraints and logged is None and wide is not None
        if polish and not (early_stop is not None and early_stop()):
            if info: print("fvGP local optimization, continuing from the best result")
            report = None if callback is None else \
                (lambda x, f, start, iteration: callback(x, f, k, iteration))    # still part of the last start
            polished = GPtraining.local_optimize(
                objective_function, objective_function_gradient, objective_function_hessian, hyperparameter_bounds,
                np.clip(x, hyperparameter_bounds[:, 0], hyperparameter_bounds[:, 1]), n_restarts=1,
                tolerance=tolerance, max_iter=max_iter, log_scale="auto", info=info, callback=report,
                early_stop=early_stop, objective_error=objective_error)
            if polished[1] < f: x, f = polished
        return x, f

    @staticmethod
    def climb(objective_function, objective_function_gradient, hyperparameter_bounds, x, curvature=None, tolerance=0.0001,
              max_iter=120, info=False, objective_error=None, gain=None):
        """The minimum of a negative log-likelihood near ``x``, by quasi-Newton steps for the logarithms of the
        hyperparameters (:py:mod:`fvgp.quasi_newton`), until the next one promises less than ``100 * tolerance``: 0.01 in
        log-likelihood by default, a factor of 1.01 in probability. ``gain`` replaces that limit.

        ``curvature`` is that at ``x``, if it is known; else it takes one gradient per hyperparameter. Returns the
        hyperparameters, the objective and the curvature there.
        """
        bounds = np.asarray(hyperparameter_bounds, dtype=float)
        logs = np.log(bounds)

        def to_theta(t): return np.clip(np.exp(t), bounds[:, 0], bounds[:, 1])

        def evaluate(t):
            theta = to_theta(t)
            return -float(objective_function(theta)), lambda: -theta * objective_function_gradient(theta)
        t = np.log(np.clip(x, bounds[:, 0], bounds[:, 1]))
        if curvature is None:
            # the gradient takes what the objective leaves behind, so asking for both costs little more
            curvature = quasi_newton.curvature(lambda t: evaluate(t)[1](), t, logs)
        last = [-np.inf]

        def report(t, value, iteration):
            if info: print(f"fvGP local iteration {iteration}: f(x)= {-value}")
            gained, last[0] = value - last[0], value
            return objective_error is not None and gained < 10. * objective_error()     # else it compares rounding errors
        t, value, curvature = quasi_newton.climb(evaluate, t, curvature, logs, max_iter,
                                                    gain=100. * tolerance if gain is None else gain, report=report)
        return to_theta(t), -value, curvature

    @staticmethod
    def adam_optimize(
        nlml,
        grad_nlml,
        theta0,
        lr=1e-2,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        max_iter=1000,
        tol=1e-6,
        callback=None,
        early_stop=None,
    ):
        """
        Adam optimizer for GP hyperparameters.

        Parameters
        ----------
        nlml : callable
            Negative log marginal likelihood: f(theta) -> scalar
        grad_nlml : callable
            Gradient of nlml: g(theta) -> ndarray (d,)
        theta0 : ndarray
            Initial parameter vector (d,)
        lr : float
            Learning rate
        beta1 : float
            Exponential decay for first moment
        beta2 : float
            Exponential decay for second moment
        eps : float
            Numerical stability constant
        max_iter : int
            Maximum iterations
        tol : float
            Stopping tolerance on parameter update norm
        callback : callable or None
            Optional: callback(theta, fval, grad, iteration)

        Returns
        -------
        theta : ndarray
            Optimized parameters
        history : dict
            Optimization trace
        """

        theta = theta0.copy()
        d = theta.size

        m = np.zeros(d)  # first moment
        v = np.zeros(d)  # second moment

        history = {
            "theta": [],
            "nlml": [],
            "grad_norm": [],
        }

        for t in range(1, max_iter + 1):
            fval = nlml(theta)
            g = grad_nlml(theta)

            # Adam moments
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g ** 2)

            # Bias correction
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)

            # Parameter update
            step = lr * m_hat / (np.sqrt(v_hat) + eps)
            theta_new = theta - step

            # Bookkeeping
            history["theta"].append(theta.copy())
            history["nlml"].append(fval)
            history["grad_norm"].append(np.linalg.norm(g))

            if callback is not None:
                callback(theta, fval, g, t)

            # Convergence check or external stop signal
            if np.linalg.norm(theta_new - theta) < tol or (early_stop is not None and early_stop()):
                theta = theta_new
                break

            theta = theta_new

        return theta, history

    @staticmethod
    def _in_bounds(v, bounds):
        assert isinstance(bounds, np.ndarray), "bounds must be np.ndarray"
        if np.any(v < bounds[:, 0]) or np.any(v > bounds[:, 1]): return False
        return True

    def __getstate__(self):
        # `bo_info` carries the fitted surrogate GP, whose prior mean is a closure over
        # the observed data and so cannot be pickled. The diagnostics themselves are
        # plain arrays, so drop only the surrogate and keep the rest.
        bo_info = self.bo_info
        if isinstance(bo_info, dict) and bo_info.get("surrogate") is not None:
            bo_info = {k: v for k, v in bo_info.items() if k != "surrogate"}
        state = dict(
            data=self.data,
            mcmc_info=self.mcmc_info,
            bo_info=bo_info,
            hyperparameters=self.hyperparameters
            )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

