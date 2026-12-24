import numpy as np
import warnings
from loguru import logger
import inspect
from scipy.sparse import issparse


def _warn_matrix_noise(source):
    # FutureWarning rather than DeprecationWarning: the latter is hidden outside __main__,
    # and the users this concerns call fvGP from scripts and notebooks
    warnings.warn(
        f"A {source} returning a noise matrix is deprecated: return the noise variances as a "
        f"vector (one per data point). Correlated noise belongs in the kernel function. "
        f"linalg_mode 'low_rank' already requires vector noise.", FutureWarning, stacklevel=3)


def default_noise_variance(y_data):
    """The noise variance before training, if none is given: (1% of the mean |y|)^2."""
    return (np.mean(abs(y_data)) / 100.0)**2


class GPlikelihood:
    # position of the learned noise variance in the hyperparameters; None if the noise is the user's
    noise_index = None

    def __init__(self,
                 data,
                 trainer,
                 noise_function=None,
                 noise_function_grad=None,
                 noise_index=None,
                 ):

        self.data = data
        self.trainer = trainer
        assert self.noise_variances is None or isinstance(self.noise_variances, np.ndarray), \
            "noise_variances must be None or np.ndarray"

        if isinstance(self.noise_variances, np.ndarray):
            assert np.ndim(self.noise_variances) == 1, "noise_variances must be 1-d"
            assert np.all(self.noise_variances > 0.0), "all noise_variances must be positive"

        if self.noise_variances is not None and callable(noise_function):
            raise Exception("Noise function and measurement noise provided. Decide which one to use.")

        self.v_n_params = 2
        if callable(noise_function):
            self.noise_function = noise_function
            self.v_n_params = len(inspect.signature(noise_function).parameters)
        elif self.noise_variances is not None:
            self.noise_function = self._measured_noise_function
        else:
            self.noise_index = noise_index
            if self.learns_noise(self.hyperparameters):
                warnings.warn(
                    "No noise function or measurement noise provided. "
                    f"One noise variance for all points is learned as the last hyperparameter, number {noise_index}.",
                    stacklevel=2)
            else:
                warnings.warn(
                    "No noise function or measurement noise provided. "
                    "Noise variances will be set to (0.01 * mean(|y_data|))^2.",
                    stacklevel=2)
            self.noise_function = self._default_noise_function

        if callable(noise_function_grad):
            self.noise_function_grad = noise_function_grad
        elif callable(noise_function):
            if self.gradient_per_direction is True:
                self.noise_function_grad = self._finitediff_dnoise_dh_econ
            else:
                self.noise_function_grad = self._finitediff_dnoise_dh
        else:
            if self.gradient_per_direction is True:
                self.noise_function_grad = self._default_dnoise_dh_econ
            else:
                self.noise_function_grad = self._default_dnoise_dh
        self.V = self.calculate_V(self.x_data, self.hyperparameters)

    ##################################################################################
    @property
    def args(self):
        return self.data.args

    @property
    def hyperparameters(self):
        return self.trainer.hyperparameters

    @property
    def x_data(self):
        return self.data.x_data

    @property
    def y_data(self):
        return self.data.y_data

    @property
    def noise_variances(self):
        return self.data.noise_variances

    @property
    def gradient_per_direction(self):
        return self.data.gradient_per_direction

    @property
    def gp2Scale(self):
        return self.data.gp2Scale

    ##################################################################################
    #functions available from outside the class
    def update_state(self):
        logger.debug("Updating noise matrix V after new hyperparameters communicated.")
        self.V = self.calculate_V(self.x_data, self.hyperparameters)

    def calculate_V(self, x_data, hyperparameters):
        logger.debug("Calculating V.")
        if self.v_n_params == 2: noise = self.noise_function(x_data, hyperparameters)
        elif self.v_n_params == 3: noise = self.noise_function(x_data, hyperparameters, self.args)
        else: raise Exception("No valid noise function signature.")
        if np.ndim(noise) == 2 or issparse(noise): _warn_matrix_noise("noise_function")
        return noise

    def calculate_V_grad(self, x, hyperparameters, direction=None):
        logger.debug("calculating noise gradient")
        if self.gradient_per_direction is True:
            grad = self.noise_function_grad(x, hyperparameters, direction)
            if np.ndim(grad) == 2: _warn_matrix_noise("noise_function_grad")
        else:
            grad = self.noise_function_grad(x, hyperparameters)
            if np.ndim(grad) == 3: _warn_matrix_noise("noise_function_grad")
        return grad

    ##################################################################################
    def learns_noise(self, hyperparameters):
        """Whether these hyperparameters end with a noise variance. Without it the default noise is a constant."""
        return self.noise_index is not None and len(hyperparameters) == self.noise_index + 1

    def _default_noise_function(self, x, hyperparameters):
        # abs: optimizers without bounds (adam) can step below 0; the length scales are symmetric there, too
        if self.learns_noise(hyperparameters): return np.full(len(x), abs(hyperparameters[self.noise_index]))
        return np.full(len(x), default_noise_variance(self.y_data))

    def _measured_noise_function(self, x, hyperparameters):
        if self._is_x_data(x):
            return self.noise_variances
        # measured noise says nothing about other points; a constant is exact only if the noise was
        if not np.all(self.noise_variances == self.noise_variances[0]):
            warnings.warn(
                "Noise at points other than the data is estimated as mean(noise_variances) "
                "because the measured noise is heteroscedastic and there is no noise model. "
                "Quantities that add noise (posterior_covariance(add_noise=True), picp, nlpd, crps, ...) "
                "depend on that estimate; provide a noise_function to model the noise instead.",
                stacklevel=2)
        return np.zeros((len(x))) + np.mean(self.noise_variances)

    def _is_x_data(self, x):
        # by content, not length: prediction points can coincide in number with the data
        x_data = self.x_data
        if x is x_data: return True
        if len(x) != len(x_data): return False
        if isinstance(x, np.ndarray) and isinstance(x_data, np.ndarray): return np.array_equal(x, x_data)
        # non-Euclidean points are opaque objects: compare by identity, never through numpy
        return all(a is b for a, b in zip(x, x_data))

    def _default_dnoise_dh(self, x, hps):
        gr = np.zeros((len(hps), len(x)))
        if self.learns_noise(hps): gr[self.noise_index] = np.copysign(1.0, hps[self.noise_index])
        return gr

    def _default_dnoise_dh_econ(self, x, hps, i):
        return self._default_dnoise_dh(x, hps)[i]

    ##########################
    def _finitediff_dnoise_dh(self, x, hps):
        gr = np.array([np.zeros(self.V.shape)] * len(hps))
        for i in range(len(hps)):
            temp_hps1 = np.array(hps)
            temp_hps1[i] = temp_hps1[i] + 1e-6
            temp_hps2 = np.array(hps)
            temp_hps2[i] = temp_hps2[i] - 1e-6
            a = self.calculate_V(x, temp_hps1)
            b = self.calculate_V(x, temp_hps2)
            gr[i] = (a - b) / 2e-6
        return gr

    ##########################
    def _finitediff_dnoise_dh_econ(self, x, hps, i):
        temp_hps1 = np.array(hps)
        temp_hps1[i] = temp_hps1[i] + 1e-6
        temp_hps2 = np.array(hps)
        temp_hps2[i] = temp_hps2[i] - 1e-6
        a = self.calculate_V(x, temp_hps1)
        b = self.calculate_V(x, temp_hps2)
        gr = (a - b) / 2e-6
        return gr

    def __getstate__(self):
        state = dict(
            data=self.data,
            trainer=self.trainer,
            V=self.V,
            noise_function=self.noise_function,
            noise_function_grad=self.noise_function_grad,
            v_n_params=self.v_n_params,
            noise_index=self.noise_index
            )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # the default gradients were static methods up to 4.11.1: bind those of older pickles
        name = getattr(self.noise_function_grad, "__name__", None)
        if name in ("_default_dnoise_dh", "_default_dnoise_dh_econ") and \
                not hasattr(self.noise_function_grad, "__self__"):
            self.noise_function_grad = getattr(self, name)
