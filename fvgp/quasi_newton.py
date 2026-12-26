"""Newton-like ascent of a log-likelihood that starts from a known curvature.

Training on many points often begins near the optimum: found on a part of the data, or on nearly the same data.
What is known there, besides the position, is the curvature, which grows in proportion to the number of points. With it the
first step is already a good one, and a few evaluations are enough. L-BFGS-B cannot be given a curvature: its first
steps are spent on finding the scale of the problem, each at the price of a full evaluation.

The coordinates t should be logarithms of hyperparameters, where a step of 1 is a large one.
"""
from types import SimpleNamespace

import numpy as np

SEARCH_AGAIN = 1.2      # a model searches from several starts again once it has this many times more data


def trained_state(hyperparameters, curvature, points, resume=None, start=None, weak_prior=False):
    """What training leaves for the next one: the result, the curvature there, the number of points, that at the last
    search from several starts, the start of that search, and whether there was a prior on the length scales. ``resume``: the state it went on from."""
    if resume is not None and not still_good(resume, points): resume = None
    return SimpleNamespace(hyperparameters=np.array(hyperparameters), curvature=curvature, points=points,
                           searched=points if resume is None else resume.searched,
                           start=start if resume is None else resume.start,
                           weak_prior=weak_prior)


def still_good(trained, points):
    """Whether training can go on from the state ``trained`` with a few steps: some data came since, but not many, as in
    a loop that measures and trains by turns. Without new data the user wants another search."""
    return trained is not None and trained.points < points < SEARCH_AGAIN * trained.searched


def curvature(slope, t, bounds, step=1e-3, here=None):
    """Minus the Hessian at t, from differences of the gradient ``slope(t)``, made positive definite.
    ``here`` is slope(t), if it is known."""
    if here is None: here = slope(t)
    rows = []
    for i in range(len(t)):
        e = np.zeros(len(t))
        e[i] = step if t[i] + step <= bounds[i, 1] else -step
        rows.append(-(slope(t + e) - here) / e[i])
    values, vectors = np.linalg.eigh((np.array(rows) + np.array(rows).T) / 2)
    values = np.maximum(np.abs(values), 1e-6 * np.abs(values).max() + 1e-12)
    return (vectors * values) @ vectors.T


def _step(H, slope):
    """(H + c)^-1 slope with the smallest c >= 0 (up to a factor of 2) for which no entry exceeds 1.

    Shrinking H^-1 slope as a whole would let one flat direction, such as the length scale of an input without influence,
    stop the progress in all the others."""
    values, vectors = np.linalg.eigh(H)
    values, along = np.maximum(values, 1e-12 * max(values[-1], 1e-300)), vectors.T @ slope
    c = 0.0
    while True:
        step = vectors @ (along / (values + c))
        if np.abs(step).max() <= 1.0: return step
        c = max(2.0 * c, 1e-6 * values[-1])


def climb(evaluate, t, H, bounds, max_iter, gain=0.01, report=None):
    """
    Projected quasi-Newton ascent (BFGS) from t, until the next step promises less than ``gain``, or a
    step of less than ten times that has gained what it promised.

    ``evaluate(t)`` returns the value and its gradient, or a function without arguments that computes the gradient
    if called right away: a step that is taken back does not need it. ``H`` is the curvature at t. ``report(t, value, iteration)``,
    if given, is called after every step and ends the ascent by returning True. Returns t, its value and the curvature.
    """
    def of(slope): return slope() if callable(slope) else slope

    value, slope = evaluate(t)
    slope, H = of(slope), H.copy()
    for iteration in range(max_iter):
        free = ~(((t <= bounds[:, 0]) & (slope < 0)) | ((t >= bounds[:, 1]) & (slope > 0)))
        step = np.zeros(len(t))
        if free.any(): step[free] = _step(H[np.ix_(free, free)], slope[free])
        if 0.5 * slope @ step < gain: break
        for _ in range(10):
            new = np.clip(t + step, *bounds.T)
            expected = slope @ (new - t) - 0.5 * (new - t) @ H @ (new - t)
            new_value, new_slope = evaluate(new)
            if new_value >= value: break
            step = step / 4
        else: break
        # a small step that gained what the parabola says leaves next to nothing: the last gradient would only confirm it
        if expected < 10. * gain and abs(new_value - value - expected) <= 0.3 * expected:
            t, value = new, new_value
            if report is not None: report(t, value, iteration + 1)
            break
        new_slope = of(new_slope)
        s, d = new - t, slope - new_slope
        if s @ d > 1e-10 * np.linalg.norm(s) * np.linalg.norm(d):
            Hs = H @ s
            H = H + np.outer(d, d) / (s @ d) - np.outer(Hs, Hs) / (s @ Hs)
        t, value, slope = new, new_value, new_slope
        if report is not None and report(t, value, iteration + 1): break
    return t, value, H
