"""Distribution-free uncertainty: split conformal, CQR, prediction sets, risk control.

Everything here is a small pure function on arrays, so each guarantee can be tested by
simulation (see ``tests/test_conformal.py``). The guarantees are marginal and assume the
calibration and test data are exchangeable. A new disaster is not exchangeable with past
ones, which is why calibration below is grouped by event and why the evaluation reports
the coverage actually achieved on an event the models never saw.

References: Romano et al. 2019 (CQR); Angelopoulos et al. 2024 (conformal risk control);
Sadinle et al. 2019 (least ambiguous sets).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def conformal_quantile(scores: ArrayLike, level: float) -> float:
    """The ``ceil((n + 1) * level)``-th smallest score, or infinity if n is too small."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = int(np.ceil((ordered.size + 1) * level))
    return float(ordered[rank - 1]) if 1 <= rank <= ordered.size else float("inf")


def worst_group_quantile(scores: ArrayLike, groups: ArrayLike, level: float, min_size: int = 10) -> float:
    """The largest of the per-group conformal quantiles.

    A pooled quantile is right for a random item from the known events, not for a new event.
    With few events no method can guarantee coverage on the next one, so this takes the
    correction that the hardest known event would have needed. Groups too small for a
    quantile of their own are pooled, and never count as easier than their largest score.
    """
    scores, groups = np.asarray(scores, dtype=float), np.asarray(groups)
    names, sizes = np.unique(groups, return_counts=True)
    small = np.isin(groups, names[sizes < min_size])
    found = [conformal_quantile(scores[groups == g], level) for g in names[sizes >= min_size]]
    if small.any():
        rest = conformal_quantile(scores[small], level)
        found.append(rest if np.isfinite(rest) else float(scores[small].max()))
    return max(found)


def cqr_scores(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> FloatArray:
    """How far each truth falls outside its predicted band (negative when inside)."""
    y, lower, upper = (np.asarray(v, dtype=float) for v in (y, lower, upper))
    return np.maximum(lower - y, y - upper)


def grouped_cqr(
    features: FloatArray,
    y: FloatArray,
    groups: ArrayLike,
    fit: Callable[[FloatArray, FloatArray], Callable[[FloatArray], tuple[FloatArray, FloatArray]]],
    level: float,
) -> float:
    """Conformal correction where every score comes from a model that never saw that group.

    Holding out whole events, not random samples, puts the event-to-event shift into the
    scores, and the correction is the one the hardest event needed.
    """
    groups = np.asarray(groups)
    scores = np.empty(len(y))
    for group in np.unique(groups):
        held = groups == group
        predict = fit(features[~held], y[~held])
        lower, upper = predict(features[held])
        scores[held] = cqr_scores(y[held], lower, upper)
    return worst_group_quantile(scores, groups, level)


def risk_controlling_threshold(
    losses: FloatArray, thresholds: ArrayLike, alpha: float, bound: float = 1.0
) -> tuple[float, bool]:
    """Largest threshold whose expected loss is at most ``alpha``.

    ``losses[i, j]`` is the loss of calibration item ``i`` at ``thresholds[j]``, which must be
    non-decreasing in the threshold. Returns the threshold and whether the target was
    reachable; when it is not, the smallest threshold is returned with ``False``.
    """
    thresholds = np.asarray(thresholds, dtype=float)
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError("thresholds must be strictly increasing")
    n = losses.shape[0]
    adjusted = (losses.sum(axis=0) + bound) / (n + 1)
    allowed = np.flatnonzero(adjusted <= alpha)
    if allowed.size == 0:
        return float(thresholds[0]), False
    return float(thresholds[allowed[-1]]), True


def label_set_threshold(probabilities: FloatArray, labels: ArrayLike, level: float) -> float:
    """Score cut-off for least ambiguous prediction sets."""
    labels = np.asarray(labels, dtype=int)
    return conformal_quantile(1 - probabilities[np.arange(len(labels)), labels], level)


def label_sets(probabilities: FloatArray, cutoff: float) -> NDArray[np.bool_]:
    """Boolean membership matrix. The top class is always included, so no set is empty."""
    member = (1 - probabilities) <= cutoff
    member[np.arange(len(member)), probabilities.argmax(axis=1)] = True
    return member


@dataclass(frozen=True)
class Coverage:
    """Achieved coverage with a Wilson interval, because test sets here are small."""

    achieved: float
    low: float
    high: float
    n: int
    mean_width: float


def coverage(y: ArrayLike, lower: ArrayLike, upper: ArrayLike, z: float = 1.96) -> Coverage:
    y, lower, upper = (np.asarray(v, dtype=float) for v in (y, lower, upper))
    n = y.size
    if n == 0:
        return Coverage(float("nan"), 0.0, 1.0, 0, float("nan"))
    p = float(np.mean((y >= lower) & (y <= upper)))
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return Coverage(p, float(max(0, centre - half)), float(min(1, centre + half)), n, float(np.mean(upper - lower)))


def softmax(logits: FloatArray, temperature: float = 1.0) -> FloatArray:
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(logits: FloatArray, labels: ArrayLike) -> float:
    """Single-parameter calibration by minimising the negative log-likelihood."""
    from scipy.optimize import minimize_scalar

    labels = np.asarray(labels, dtype=int)

    def loss(log_t: float) -> float:
        p = softmax(logits, float(np.exp(log_t)))
        return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1)).mean())

    return float(np.exp(minimize_scalar(loss, bounds=(-2.5, 2.5), method="bounded").x))


def expected_calibration_error(probabilities: FloatArray, labels: ArrayLike, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == np.asarray(labels)
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)
