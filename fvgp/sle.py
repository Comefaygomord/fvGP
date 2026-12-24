"""The sparse landmark embedding (SLE) kernel, split so that gp2Scale can use it.

A point x is embedded by its bumps around m landmarks, phi_l(x) = b(rho(x, z_l)), and the
kernel is a Matern (or RBF) function of the distance between embeddings,

    k(x, x') = sigma^2 kappa_1(w),   w = (q(x) + q(x') - 2 phi(x)^T phi(x')) / l^2,   q = |phi|^2.

It is positive definite for any distance rho, but dense: two points sharing no landmark still
have the covariance sigma^2 kappa_1((q(x) + q(x')) / l^2). Subtracting that far field leaves
an exactly sparse, positive semi-definite S, and the far field itself has low rank, because
kappa_1 is a positive mixture of exponentials, kappa_1(w) = sum_j omega_j exp(-tau_j w):

    K = S + U U^T,   U_ij = sigma sqrt(omega_j) exp(-tau_j q(x_i) / l^2).

:py:class:`SLEKernel` gives S when it is called -- all gp2Scale's workers ever compute -- and U
and the full kernel through two methods. ``GP`` recognizes these and wraps the Woodbury
identity around the solver of the sparse part (:py:class:`fvgp.gp_lin_alg.SparsePlusLowRank`).
The derivation is in dev/sle_gp2scale_plan_rev2.md. The functions below the class choose landmarks.
"""
import copy

import numpy as np
import scipy.sparse as sparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import gammaln

_NU = (0.5, 1.5, 2.5, np.inf)

# When GP switches from its dense Matern kernel to SLEKernel by itself (dev/sle_crossover.md). Measured on
# a CPU: not where SLE becomes more accurate, which was never seen, but where training takes about as long
# with both and the dense GP, which needs six times the memory of K, is about to exceed 16 GB.
AUTO_MIN_POINTS = 15000
AUTO_MAX_DIM = 3
PER_ROW = 50            # nonzeros per row of S that the default bounds of such a GP allow


def _kappa(w, nu):
    """The inner kernel with unit variance and length scale, as a function of w = d^2."""
    w = np.maximum(w, 0.0)
    if nu == np.inf: return np.exp(-0.5 * w)
    c = np.sqrt(2.0 * nu * w)
    if nu == 0.5: return np.exp(-c)
    if nu == 1.5: return (1.0 + c) * np.exp(-c)
    return (1.0 + c + c * c / 3.0) * np.exp(-c)


def _near(far, twice_overlap):
    """w = far - twice_overlap, exactly zero where only round-off is left: for coincident embeddings,
    where a Matern 1/2 kernel would turn 1e-16 into 1e-8."""
    w = far - twice_overlap
    return np.where(w <= 1e-14 * far, 0.0, w)


def exponential_mixture(nu, tol=1e-10):
    """Weights omega > 0 and rates tau with |kappa_1(w) - sum omega exp(-tau w)| < ~tol for all w >= 0.

    A Matern kernel is a Gamma mixture of Gaussians, kappa_1(w) = E[exp(-nu w / (2 g))] with
    g ~ Gamma(nu, 1). In t = log g the integrand is analytic and decays at both ends, where the
    trapezoidal rule converges exponentially. The weights are normalized, so w = 0 is exact.
    One exact term for the RBF kernel (nu = inf).
    """
    if nu == np.inf: return np.ones(1), np.full(1, 0.5)
    step = 0.8 * np.pi ** 2 / np.log(10.0 / tol)
    lower = (np.log(0.1 * tol) + gammaln(nu + 1.0)) / nu           # where the Gamma mass below falls under tol / 10
    upper = np.log(np.log(10.0 / tol) + 4.0 * nu)                  # likewise above
    t = np.arange(lower, upper + step, step)
    omega = np.exp(nu * t - np.exp(t))
    return omega / omega.sum(), 0.5 * nu * np.exp(-t)


class SLEKernel:
    """The SLE kernel as a split kernel, K = S + U U^T; pass it as ``GP(kernel_function=...)``.

    Hyperparameters: ``[sigma^2, l, beta, r]``, or ``[sigma^2, l, beta, r_1, ..., r_D]`` with
    ``ard=True``: signal variance, length scale in the embedding space, flatness and support
    radius of the bumps. A bump amplitude would be redundant: only its ratio to l matters.
    Mean and noise functions use the indices after these. A small radius makes S sparse, but
    every data point should have a landmark within r of it: points outside all supports have
    the same embedding, zero, and are perfectly correlated. See :py:meth:`hyperparameter_bounds`.

    Parameters
    ----------
    landmarks : np.ndarray, list, "all" or "cover", optional
        Landmark positions in the input space, fixed for good: data can be appended as with any
        kernel. See :py:func:`farthest_point_landmarks` and the functions next to it.
        ``"all"`` (default) makes every data point a landmark, and ``"cover"`` every data point that has
        no landmark within ``spacing``. These two follow the data: when the landmarks change
        with an append, all of K changes, and ``GP`` recomputes it.
    spacing : float, optional
        The covering distance of ``landmarks="cover"``.
    nu : float, optional
        Smoothness of the inner Matern kernel: 0.5, 1.5 (default), 2.5, or ``np.inf`` for RBF.
    distance : callable, optional
        ``distance(x1, x2)`` returns the (len(x1), len(x2)) matrix of distances; any
        dissimilarity with rho(x, x) = 0 is allowed, on any input space. Default: Euclidean,
        with a k-d tree that never forms the dense matrix.
    ard : bool, optional
        One radius per input dimension; only with the default distance.
    neighbors : int, optional
        Adapt the supports to the density of the data: the radius of a landmark becomes r s_l, with
        s_l the distance from landmark l to its ``neighbors``-th nearest data point (10 works well).
        Supports are then wide where data is thin, and S has similar numbers of nonzeros in every
        row. r is a dimensionless factor. The s_l follow the data: whenever an append changes one,
        ``GP`` recomputes K. ``SLEKernel(neighbors=10)`` was the best choice in dev/sle_landmarks.md.
    """

    def __init__(self, landmarks="all", spacing=None, nu=1.5, distance=None, ard=False, neighbors=None):
        if nu not in _NU: raise ValueError(f"nu must be one of {_NU}, not {nu}.")
        if ard and distance is not None: raise ValueError("ard=True needs the default, Euclidean distance.")
        self.rule = landmarks if isinstance(landmarks, str) else None
        if self.rule not in (None, "all", "cover"):
            raise ValueError(f"landmarks must be positions, 'all' or 'cover', not {landmarks!r}.")
        if (self.rule == "cover") != (spacing is not None):
            raise ValueError("landmarks='cover' needs a spacing, and nothing else does.")
        if neighbors is not None and neighbors < 1: raise ValueError("neighbors must be a positive integer.")
        self.landmarks = None if self.rule else landmarks
        self.neighbors, self.scales = neighbors, None
        self.spacing, self.nu, self.distance, self.ard = spacing, nu, distance, ard
        self.omega, self.tau = exponential_mixture(nu)

    # ---- the split-kernel interface of GP ----------------------------------------------
    def __call__(self, x1, x2, hyperparameters):
        """S(x1, x2), a sparse matrix: nonzero only where two points share a landmark."""
        sigma2, length = hyperparameters[0], hyperparameters[1]
        (phi1, q1) = embedded = self._embed(x1, hyperparameters)
        (phi2, q2) = embedded if x2 is x1 else self._embed(x2, hyperparameters)
        G = (phi1 @ phi2.T).tocoo()
        far = (q1[G.row] + q2[G.col]) / length ** 2
        near = _near(far, 2.0 * G.data / length ** 2)
        return sparse.csr_matrix((sigma2 * (_kappa(near, self.nu) - _kappa(far, self.nu)), (G.row, G.col)),
                                 shape=G.shape)

    def low_rank_factor(self, x, hyperparameters):
        """U(x), dense, (len(x), Q)."""
        q = self._embed(x, hyperparameters)[1]
        return np.sqrt(hyperparameters[0] * self.omega) * np.exp(-np.outer(q, self.tau) / hyperparameters[1] ** 2)

    def full(self, x1, x2, hyperparameters):
        """The kernel itself, dense."""
        (phi1, q1) = embedded = self._embed(x1, hyperparameters)
        (phi2, q2) = embedded if x2 is x1 else self._embed(x2, hyperparameters)
        far = (q1[:, None] + q2[None, :]) / hyperparameters[1] ** 2
        w = _near(far, 2.0 * (phi1 @ phi2.T).toarray() / hyperparameters[1] ** 2)
        return hyperparameters[0] * _kappa(w, self.nu)

    def for_data(self, x):
        """This kernel if its landmarks and scales fit the data ``x``, else a copy whose do."""
        if self.rule is None: landmarks = self.landmarks
        elif self.rule == "cover": landmarks = cover_landmarks(x, self.spacing, self.landmarks, self.distance)
        else: landmarks = x
        scales = None if self.neighbors is None else self._scales(landmarks, x)
        if self.landmarks is not None and len(landmarks) == len(self.landmarks) and \
                np.array_equal(scales, self.scales) and \
                all(np.array_equal(a, b) for a, b in zip(landmarks, self.landmarks)): return self
        kernel = copy.copy(self)
        kernel.landmarks, kernel.scales = landmarks, scales
        return kernel

    def _scales(self, landmarks, x):
        """Distance from every landmark to its ``neighbors``-th nearest data point, itself not counted."""
        k = min(self.neighbors + 1, len(x))
        if self.distance is None: scales = cKDTree(x).query(landmarks, k=[k])[0][:, 0]
        else: scales = np.partition(_distances(landmarks, x, self.distance), k - 1, axis=1)[:, k - 1]
        # repeated points would give a support of radius zero
        return np.maximum(scales, 1e-6 * np.max(scales) or 1.0)

    # ---- hyperparameters ---------------------------------------------------------------
    def n_hyperparameters(self, input_dim=1):
        return 3 + (input_dim if self.ard else 1)

    def hyperparameter_bounds(self, x, y, per_row=None):
        """Bounds for training on (x, y), (H, 2).

        The radius starts at the covering radius, the largest distance from a data point to its
        nearest landmark (for ``"all"`` to its nearest other data point), so that no data point is
        outside every support, and ends at the largest distance from a landmark. The upper end is
        generous; lower it to bound the number of nonzeros of S, which is what decides the cost.
        ``per_row`` does that: the radius ends where S has that many nonzeros per row, estimated on
        300 points, and starts at 0.4 times that if the covering radius is larger.
        With ``neighbors`` all of this is in units of the scales s_l.
        """
        kernel = self.for_data(x)
        variance = float(np.var(y)) or 1.0
        # from one landmark, the triangle inequality gives half the largest distance at least
        largest = float(np.max(_distances(x, kernel.landmarks[:1], self.distance)))
        if kernel.scales is not None:
            nearest = kernel._nearest_in_scales(x)
            largest /= float(np.min(kernel.scales))
        else: nearest = nearest_landmark_distance(x, kernel.landmarks, self.distance, exclude_self=self.rule == "all")
        lower = max(1.05 * float(np.max(nearest)), 1e-3 * largest)
        radius = [lower, max(2.0 * largest, 2.0 * lower)]
        if per_row is not None:
            upper = kernel._radius_for(x, per_row, 1e-3 * lower, radius[1])
            radius = [min(lower, 0.4 * upper), upper]
        return np.array([[1e-2 * variance, 1e2 * variance], [5e-2, 5e1], [1e-1, 1e1]]
                        + [radius] * (self.n_hyperparameters(np.shape(x)[1]) - 3 if self.ard else 1))

    def _radius_for(self, x, per_row, low, high):
        """The largest radius in [low, high] with about ``per_row`` nonzeros per row of S."""
        probe = _take(x, range(0, len(x), max(1, len(x) // 300)))
        shape = np.ones(self.n_hyperparameters(np.shape(x)[1]) if self.ard else 4)

        def exceeds(radius):
            shape[3:] = radius
            return self(probe, x, shape).nnz > per_row * len(probe)

        # The nonzeros grow with the radius, so once one radius is too large every larger one is. It is
        # approached from below: S at the upper end of the range would be a full matrix.
        fits, too_large = 0.0, low
        while too_large < high and not exceeds(too_large): fits, too_large = too_large, 2.0 * too_large
        for _ in range(25):
            middle = np.sqrt(low * high)
            if middle >= too_large or (middle > fits and exceeds(middle)): high = middle
            else: low = middle
        return low

    def _scale_groups(self):
        """The landmarks in groups whose scales s_l differ by less than a factor sqrt(2), as index arrays."""
        group = np.floor(2.0 * np.log2(self.scales)).astype(int)
        order = np.argsort(group, kind="stable")
        return np.split(order, np.flatnonzero(np.diff(group[order])) + 1)

    def _nearest_in_scales(self, x):
        """min over the landmarks of distance / s_l, for every point, in chunks of 1000 points. The
        landmark a point itself is does not count for ``"all"``."""
        k = 1 if self.rule == "all" and len(self.landmarks) > 1 else 0
        if self.distance is None: return self._nearest_by_trees(x, k)
        return np.concatenate([
            np.partition(_distances(x[i:i + 1000], self.landmarks, self.distance) / self.scales, k, axis=1)[:, k]
            for i in range(0, len(x), 1000)])

    def _nearest_by_trees(self, x, k):
        """:py:meth:`_nearest_in_scales` for Euclidean distances: the (k+1)-th smallest distance / s_l, exact.

        One k-d tree per group of similar scales. The n nearest landmarks of a group settle it for a
        point if the n-th distance over the largest scale of the group is not below the answer, because
        every other landmark is farther; where it is, more neighbors are looked at.
        """
        x, landmarks, groups = np.asarray(x), np.asarray(self.landmarks), self._scale_groups()
        trees = [cKDTree(landmarks[group]) for group in groups]
        smallest = np.full((len(x), len(groups), k + 1), np.inf)       # the k + 1 smallest ratios of each group
        beyond = np.full((len(x), len(groups)), np.inf)                # no ratio not looked at is smaller

        def look(g, points, n):
            group, n = groups[g], min(n, len(groups[g]))
            d, neighbor = trees[g].query(x[points], k=np.arange(1, n + 1), workers=-1)
            ratio = np.sort(d / self.scales[group][neighbor], axis=1)[:, :k + 1]
            smallest[points, g, :ratio.shape[1]] = ratio
            beyond[points, g] = np.inf if n == len(group) else d[:, -1] / np.max(self.scales[group])

        def answer(): return np.partition(smallest.reshape(len(x), -1), k, axis=1)[:, k]

        n = 8
        for g in range(len(groups)): look(g, np.arange(len(x)), n)
        while True:
            nearest = answer()
            unsettled = beyond < nearest[:, None]
            if not np.any(unsettled): return nearest
            n *= 4
            for g in range(len(groups)):
                points = np.flatnonzero(unsettled[:, g])
                for i in range(0, len(points), 1000): look(g, points[i:i + 1000], n)

    # ---- embedding ---------------------------------------------------------------------
    def _embed(self, x, hyperparameters):
        """phi(x), CSR (len(x), m), and its squared row norms q."""
        beta, radius = hyperparameters[2], hyperparameters[3]
        if self.landmarks is None:
            raise ValueError(f"The landmarks {self.rule!r} are chosen from the data: use the kernel in a GP, "
                             "or for_data(x).")
        if self.neighbors is not None and self.scales is None:
            raise ValueError("The scales of the supports come from the data: use the kernel in a GP, or for_data(x).")
        shape = (len(x), len(self.landmarks))
        if self.distance is None and self.scales is not None:
            scale = np.asarray(hyperparameters[3:3 + np.shape(x)[1]]) if self.ard else radius
            points, centers = np.asarray(x) / scale, np.asarray(self.landmarks) / scale
            tree, found = cKDTree(points), []
            for group in self._scale_groups():
                pairs = tree.sparse_distance_matrix(cKDTree(centers[group]), np.max(self.scales[group]),
                                                    output_type="ndarray")
                j, v = group[pairs["j"]], pairs["v"]
                keep = v < self.scales[j]
                found.append((pairs["i"][keep], j[keep], (v[keep] / self.scales[j[keep]]) ** 2))
            i, j, u = (np.concatenate(part) for part in zip(*found))
        elif self.distance is None:
            scale = np.asarray(hyperparameters[3:3 + np.shape(x)[1]]) if self.ard else radius
            pairs = cKDTree(np.asarray(x) / scale).sparse_distance_matrix(
                cKDTree(np.asarray(self.landmarks) / scale), 1.0, output_type="ndarray")
            i, j, u = pairs["i"], pairs["j"], pairs["v"] ** 2
        else:
            u = np.asarray(self.distance(x, self.landmarks)) / radius
            u = (u if self.scales is None else u / self.scales) ** 2
            i, j = np.nonzero(u < 1.0)
            u = u[i, j]
        inside = u < 1.0
        b = np.exp(beta - beta / (1.0 - u[inside]))
        phi = sparse.csr_matrix((b, (i[inside], j[inside])), shape=shape)
        return phi, np.asarray(phi.multiply(phi).sum(axis=1)).ravel()


##########################################################################
# Choosing landmarks. All but k-means need only distances, so they work on any input space.
##########################################################################
def _distances(x1, x2, distance=None):
    return np.asarray(cdist(x1, x2) if distance is None else distance(x1, x2))


def _take(x, indices):
    return [x[i] for i in indices] if isinstance(x, list) else x[indices]


def nearest_landmark_distance(x, landmarks, distance=None, exclude_self=False):
    """Distance from every point to its nearest landmark; its maximum is the covering radius.

    ``exclude_self`` ignores one landmark at distance zero per point, for landmarks that are the
    points themselves."""
    k = 2 if exclude_self and len(landmarks) > 1 else 1
    if distance is None: return cKDTree(landmarks).query(x, k=[k])[0][:, 0]
    return np.partition(_distances(x, landmarks, distance), k - 1, axis=1)[:, k - 1]


def random_landmarks(x, m, seed=0):
    """``m`` data points drawn uniformly: follows the data density, may leave gaps."""
    return _take(x, np.random.default_rng(seed).choice(len(x), size=min(m, len(x)), replace=False))


def farthest_point_landmarks(x, m, distance=None, seed=0):
    """``m`` data points, each the farthest from those before it: an even cover, whatever the density.

    Its covering radius is at most twice the best possible for ``m`` landmarks (for a metric).
    O(m len(x)) distances.
    """
    chosen = [int(np.random.default_rng(seed).integers(len(x)))]
    nearest = _distances(x, _take(x, chosen), distance)[:, 0]
    while len(chosen) < min(m, len(x)):
        chosen.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, _distances(x, _take(x, chosen[-1:]), distance)[:, 0])
    return _take(x, chosen)


def kmeans_landmarks(x, m, seed=0, iterations=20):
    """``m`` k-means centers: between the two above, dense where the data is. Euclidean inputs only."""
    centers = np.array(random_landmarks(np.asarray(x, dtype=float), m, seed))
    for _ in range(iterations):
        label = cKDTree(centers).query(x)[1]
        counts = np.bincount(label, minlength=len(centers))
        for d in range(centers.shape[1]):
            sums = np.bincount(label, weights=x[:, d], minlength=len(centers))
            centers[:, d] = np.where(counts > 0, sums / np.maximum(counts, 1), centers[:, d])
    return centers


def cover_landmarks(x, spacing, landmarks=None, distance=None):
    """Every point, in order, that has no landmark within ``spacing`` yet becomes one.

    The number of landmarks follows from the extent of the data, not from its size. Given
    ``landmarks`` are kept and returned as they are if they already cover ``x``, which is what
    makes appending inside the known region cheap.
    """
    if landmarks is None: chosen, x_left = _take(x, [0]), x
    else: chosen, x_left = landmarks, x
    nearest = nearest_landmark_distance(x_left, chosen, distance)
    added = []
    for i in range(len(x)):
        if nearest[i] <= spacing: continue
        added.append(i)
        nearest = np.minimum(nearest, _distances(x, _take(x, [i]), distance)[:, 0])
    if not added: return chosen
    new = _take(x, added)
    return chosen + new if isinstance(x, list) else np.vstack([chosen, new])
