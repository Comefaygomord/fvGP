"""A weak prior on the length scales, for training with few points.

With 60 to 300 points the likelihood often has several maxima, or grows towards absurd length scales: the kernel then turns
off an input that matters, or takes noise for a wave. The most probable hyperparameters under a weak prior predict better there than
the most likely ones, and one start finds them where the likelihood needs several (dev/training_speed_2.md).

For every length scale l with the typical value c (its kernel knows it), z = log(l / c) and

    -log p(l) = W(z) (NU + 1) / 2 log(1 + z^2 / NU) + const,     W(z) = LONGER for z > 0, else 1.

This is Student's t distribution of the logarithm. Its tails are heavy, and longer length scales cost only a third, so that an input
without influence can still be turned off. The log-likelihood grows with the number of points and the prior does not:
from about a thousand points on it changes nothing.
"""
import numpy as np

NU = 3.0
LONGER = 0.3


def ranges(x):
    """The range of every input, 1 for a constant one."""
    found = np.ptp(x, axis=0)
    return np.where(found > 0.0, found, 1.0)


class WeakPrior:
    """``typical``: the typical value of every hyperparameter that is a length scale, and nan for the others."""

    def __init__(self, typical):
        self.scales = np.flatnonzero(np.isfinite(typical))
        self.center = np.log(np.asarray(typical, dtype=float)[self.scales])

    def _of(self, hyperparameters):
        z = np.log(np.asarray(hyperparameters, dtype=float)[self.scales]) - self.center
        return z, np.where(z > 0.0, LONGER, 1.0) * (NU + 1.0)

    def __call__(self, hyperparameters):
        """-log p up to a constant."""
        z, w = self._of(hyperparameters)
        return float(np.sum(0.5 * w * np.log1p(z * z / NU)))

    def gradient(self, hyperparameters):
        """The derivatives of -log p with respect to the hyperparameters."""
        z, w = self._of(hyperparameters)
        out = np.zeros(len(hyperparameters))
        out[self.scales] = w * z / (NU + z * z) / np.asarray(hyperparameters, dtype=float)[self.scales]
        return out

    def shorter(self, hyperparameters):
        """The hyperparameters with length scales three times shorter: a second start for training."""
        out = np.array(hyperparameters, dtype=float)
        out[self.scales] /= 3.0
        return out
