"""Length bins, finite-sample conformal quantiles, and prediction."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bins:
    name: str
    # Integer lower bounds; bin j covers [edges[j], edges[j+1]).
    edges: tuple[int, ...]

    def assign(self, lengths: np.ndarray) -> np.ndarray:
        a = np.asarray(lengths, dtype=int)
        if np.any(a < self.edges[0]) or np.any(a >= self.edges[-1]):
            raise ValueError(f"Token lengths outside {self.name} bin edges")
        return np.searchsorted(self.edges[1:], a, side="right")

    @property
    def count(self) -> int:
        return len(self.edges) - 1


def fixed_bins(max_tokens: int, width: int) -> Bins:
    if max_tokens < 2 or width < 1:
        raise ValueError("max_tokens must be >=2 and width >=1")
    edges = list(range(0, max_tokens + 1, width))
    if edges[-1] != max_tokens + 1:
        edges.append(max_tokens + 1)
    return Bins("fixed", tuple(edges))


def balanced_bins(design_lengths: np.ndarray, n_bins: int, max_tokens: int) -> Bins:
    """Choose boundaries using an independent design sample, never calibration scores.

    Repeated token lengths are kept together; if enough distinct boundaries do not
    exist, raise instead of silently claiming the same number of groups.
    """
    values = np.asarray(design_lengths, dtype=int)
    if len(values) == 0 or n_bins < 2:
        raise ValueError("Need design texts and at least two bins")
    if np.any((values < 0) | (values > max_tokens)):
        raise ValueError("Design lengths must lie within the chosen maximum")
    counts = np.bincount(values, minlength=max_tokens + 1)
    boundaries = np.flatnonzero(counts[:-1] > 0) + 1
    if len(boundaries) < n_bins - 1:
        raise ValueError("Too few distinct design lengths for requested bins")
    cumulative = np.cumsum(counts)[boundaries - 1]
    chosen = []
    for k in range(1, n_bins):
        candidates = [(abs(int(cumulative[i]) - k * len(values) / n_bins), int(b))
                      for i, b in enumerate(boundaries)
                      if b > (chosen[-1] if chosen else 0)]
        need_after = n_bins - 1 - k
        candidates = [item for item in candidates
                      if np.count_nonzero(boundaries > item[1]) >= need_after]
        if not candidates:
            raise ValueError("Cannot form requested number of distinct bins")
        chosen.append(min(candidates)[1])
    return Bins("balanced", tuple([0, *chosen, max_tokens + 1]))


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """Upper order statistic. Infinite threshold handles bins with too few samples."""
    values = np.asarray(scores, dtype=float)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not np.all(np.isfinite(values)):
        raise ValueError("Calibration scores must be finite")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else math.inf


def thresholds_by_bin(scores: np.ndarray, lengths: np.ndarray, bins: Bins,
                      alpha: float) -> tuple[np.ndarray, np.ndarray]:
    assignments = bins.assign(lengths)
    score_values = np.asarray(scores, dtype=float)
    counts = np.bincount(assignments, minlength=bins.count)
    thresholds = np.array([conformal_threshold(score_values[assignments == j], alpha)
                           for j in range(bins.count)])
    return thresholds, counts


def predict(scores: np.ndarray, lengths: np.ndarray, bins: Bins,
            thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indexes = bins.assign(lengths)
    chosen = np.asarray(thresholds, dtype=float)[indexes]
    return (np.asarray(scores, dtype=float) > chosen).astype(int), indexes, chosen
