"""Read frozen experimental artifacts and apply the existing decision rule.

This module never re-estimates bin boundaries or thresholds from user input.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import Bins, predict
from .data import DETECTORS


@dataclass(frozen=True)
class CalibrationBundle:
    seed: int
    alpha: float
    max_tokens: int
    configs: dict[tuple[str, str], tuple[Bins, np.ndarray]]


def available_settings(results_dir: str | Path) -> tuple[list[int], list[float]]:
    rows = pd.read_csv(Path(results_dir) / "thresholds.csv")
    return sorted(int(x) for x in rows.seed.unique()), sorted(float(x) for x in rows.alpha.unique())


def load_bundle(results_dir: str | Path, seed: int, alpha: float) -> CalibrationBundle:
    directory = Path(results_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    max_tokens = int(manifest["max_tokens"])
    threshold_rows = pd.read_csv(directory / "thresholds.csv")
    bin_rows = pd.read_csv(directory / "bins.csv")
    scores = threshold_rows[(threshold_rows.seed == seed) &
                            np.isclose(threshold_rows.alpha, alpha, rtol=0, atol=1e-12)]
    config = {}
    for detector in DETECTORS:
        for method in ("fixed", "balanced"):
            b = bin_rows[(bin_rows.seed == seed) & (bin_rows.detector == detector) &
                         (bin_rows.method == method)].sort_values("bin")
            t = scores[(scores.detector == detector) &
                       (scores.method == method)].sort_values("bin")
            if b.empty or len(b) != len(t) or b.bin.tolist() != list(range(len(b))):
                raise ValueError(f"Missing or inconsistent artifacts for {detector}/{method}")
            edges = tuple([int(b.iloc[0].lower), *b.upper.astype(int).tolist()])
            if edges[0] != 0 or edges[-1] != max_tokens + 1 or any(
                int(b.iloc[i].upper) != int(b.iloc[i+1].lower) for i in range(len(b)-1)
            ):
                raise ValueError(f"Invalid bin coverage for {detector}/{method}")
            if t.bin.tolist() != b.bin.tolist() or not np.array_equal(
                t[["lower", "upper"]].to_numpy(), b[["lower", "upper"]].to_numpy()
            ):
                raise ValueError(f"Threshold/bin mismatch for {detector}/{method}")
            thresholds = t.threshold.to_numpy(dtype=float)
            if np.isnan(thresholds).any() or np.isneginf(thresholds).any():
                raise ValueError("Invalid stored thresholds")
            config[(detector, method)] = Bins(method, edges), thresholds
    return CalibrationBundle(seed, alpha, max_tokens, config)


def decisions(bundle: CalibrationBundle,
              scores: dict[str, tuple[float, int, float]]) -> pd.DataFrame:
    """scores[detector] = (AI-oriented score, token length, detector latency ms)."""
    rows = []
    for detector in DETECTORS:
        score, length, latency_ms = scores[detector]
        if not math.isfinite(score) or not 2 <= length <= bundle.max_tokens:
            raise ValueError(f"Invalid score or token length for {detector}")
        for method in ("fixed", "balanced"):
            bins, thresholds = bundle.configs[(detector, method)]
            output, indexes, applied = predict(np.array([score]),
                                               np.array([length]), bins, thresholds)
            threshold = float(applied[0])
            conclusion = ("Tidak ditandai AI (ambang tidak informatif)"
                          if math.isinf(threshold) else
                          "Terindikasi AI" if int(output[0]) else "Tidak ditandai AI")
            rows.append({"detektor": detector, "metode": method,
                         "target_fpr": bundle.alpha, "panjang_token": length,
                         "kelompok": int(indexes[0]), "skor": score,
                         "ambang": threshold, "keputusan": conclusion,
                         "waktu_detektor_ms": latency_ms})
    return pd.DataFrame(rows)
