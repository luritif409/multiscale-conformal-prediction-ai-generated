"""Full comparison, from a scored CSV to tables and stage-by-stage charts."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import balanced_bins, fixed_bins, predict, thresholds_by_bin
from .data import read_scored_csv, split_data
from . import plots


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:
    y, p = np.asarray(labels), np.asarray(predictions)
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tn = int(np.sum((y == 0) & (p == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "tpr": recall,
            "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0}


def run(input_path: str, output_dir: str, detectors: tuple[str, ...],
        alphas: tuple[float, ...] = (.01, .005), seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
        width: int = 100, max_tokens: int = 512, n_design: int = 1000,
        n_cal: int = 4000, n_test_human: int = 2500, n_test_ai: int = 2500,
        charts: bool = True) -> pd.DataFrame:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = read_scored_csv(input_path, detectors)
    if "split" in df and len(seeds) != 1:
        raise ValueError("Preassigned splits are fixed: use exactly one seed")
    fixed = fixed_bins(max_tokens, width)
    if min(n_design, n_cal, n_test_human, n_test_ai) <= 0:
        raise ValueError("All split sizes must be positive")
    for detector in detectors:
        if df[f"length_{detector}"].max() > max_tokens:
            raise ValueError(f"length_{detector} exceeds max_tokens={max_tokens}; regenerate scores with truncation")
    all_summary, all_bins, all_thresholds, all_preds, all_by_bin = [], [], [], [], []
    for seed in seeds:
        part = split_data(df, seed, n_design, n_cal, n_test_human, n_test_ai)
        part[["id", "label", "split"]].to_csv(out / f"split_seed_{seed}.csv", index=False)
        if charts and seed == seeds[0]:
            plots.experiment_matrix(detectors, alphas, out / "plots/01_skenario.png")
            plots.data_counts(part, out / "plots/02_pembagian_data.png")
        design = part[part.split == "design"]
        cal = part[part.split == "calibration"]
        test = part[part.split == "test"]
        for detector in detectors:
            length_col, score_col = f"length_{detector}", f"score_{detector}"
            balanced = balanced_bins(design[length_col].to_numpy(), fixed.count, max_tokens)
            bin_specs = {"fixed": fixed, "balanced": balanced}
            if charts and seed == seeds[0]:
                plots.token_lengths(part, length_col, out / f"plots/03_panjang_{detector}.png")
                plots.calibration_scores(part, score_col, out / f"plots/04_skor_{detector}.png")
            for method, bins in bin_specs.items():
                assigned = bins.assign(cal[length_col].to_numpy())
                counts = np.bincount(assigned, minlength=bins.count)
                for j in range(bins.count):
                    all_bins.append({"seed": seed, "detector": detector, "method": method,
                                     "bin": j, "lower": bins.edges[j],
                                     "upper": bins.edges[j+1], "n_cal": int(counts[j])})
            bin_frame = pd.DataFrame([r for r in all_bins if r["seed"] == seed and r["detector"] == detector])
            if charts and seed == seeds[0]:
                plots.bin_counts(bin_frame, out / f"plots/05_jumlah_kelompok_{detector}.png")
                plots.bin_widths(bin_frame, out / f"plots/06_lebar_kelompok_{detector}.png")
            for alpha in alphas:
                local_thresholds, local_preds, local_by_bin = [], [], []
                for method, bins in bin_specs.items():
                    t, counts = thresholds_by_bin(cal[score_col].to_numpy(),
                                                  cal[length_col].to_numpy(), bins, alpha)
                    preds, indexes, chosen = predict(test[score_col].to_numpy(),
                                                     test[length_col].to_numpy(), bins, t)
                    for j in range(bins.count):
                        local_thresholds.append({"seed": seed, "detector": detector,
                                                 "method": method, "alpha": alpha, "bin": j,
                                                 "lower": bins.edges[j], "upper": bins.edges[j+1],
                                                 "n_cal": int(counts[j]),
                                                 "threshold": float(t[j])})
                        mask = indexes == j
                        local_by_bin.append({"seed": seed, "detector": detector,
                                             "method": method, "alpha": alpha, "bin": j,
                                             "lower": bins.edges[j], "upper": bins.edges[j+1],
                                             "n_test": int(mask.sum()),
                                             **_metrics(test.label.to_numpy()[mask], preds[mask])})
                    all_summary.append({"seed": seed, "detector": detector, "method": method,
                                        "alpha": alpha,
                                        "empty_or_infinite_bins": int(np.isinf(t).sum()),
                                        **_metrics(test.label.to_numpy(), preds)})
                    local_preds.extend({"seed": seed, "detector": detector, "method": method,
                                        "alpha": alpha, "id": row.id, "label": int(row.label),
                                        "length": int(getattr(row, length_col)),
                                        "score": float(getattr(row, score_col)),
                                        "bin": int(indexes[i]), "threshold": float(chosen[i]),
                                        "prediction": int(preds[i])}
                                       for i, row in enumerate(test.itertuples(index=False)))
                all_thresholds.extend(local_thresholds)
                all_preds.extend(local_preds)
                all_by_bin.extend(local_by_bin)
                if charts and seed == seeds[0]:
                    label = f"{alpha:g}".replace(".", "p")
                    plots.threshold_steps(pd.DataFrame(local_thresholds),
                                          out / f"plots/07_ambang_{detector}_{label}.png")
                    plots.score_vs_threshold(pd.DataFrame(local_preds),
                                             out / f"plots/08_prediksi_{detector}_{label}.png")
                    plots.confusion_matrices(pd.DataFrame(local_preds),
                                             out / f"plots/08_kebingungan_{detector}_{label}.png")
                    plots.test_score_distributions(pd.DataFrame(local_preds),
                                                   out / f"plots/08_skor_uji_{detector}_{label}.png")
                    plots.by_length(pd.DataFrame(local_by_bin), detector, alpha,
                                    out / f"plots/09_per_panjang_{detector}_{label}.png")
    frames = {"bins": pd.DataFrame(all_bins), "thresholds": pd.DataFrame(all_thresholds),
              "predictions": pd.DataFrame(all_preds), "metrics_by_bin": pd.DataFrame(all_by_bin),
              "summary": pd.DataFrame(all_summary)}
    for name, frame in frames.items(): frame.to_csv(out / f"{name}.csv", index=False)
    if charts:
        for alpha in alphas:
            label = f"{alpha:g}".replace(".", "p")
            plots.metric_comparison(frames["summary"], alpha,
                                    out / f"plots/09_perbandingan_{label}.png")
            plots.seed_variation(frames["summary"], alpha,
                                 out / f"plots/10_variasi_seed_{label}.png")
    digest = hashlib.sha256(Path(input_path).read_bytes()).hexdigest()
    manifest = {"input": str(Path(input_path).resolve()), "input_sha256": digest,
                "detectors": detectors,
                "alphas": alphas, "seeds": seeds, "width": width, "max_tokens": max_tokens,
                "n_design": n_design, "n_cal": n_cal, "n_test_human": n_test_human,
                "n_test_ai": n_test_ai,
                "score_convention": "larger means more AI-like",
                "note": "Finite-sample guarantee assumes exchangeable human texts; test FPR can exceed alpha."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return frames["summary"]
