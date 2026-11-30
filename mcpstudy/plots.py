"""Publication-style diagnostics; no test labels are inspected before calibration."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def experiment_matrix(detectors: tuple[str, ...], alphas: tuple[float, ...],
                      path: Path) -> None:
    labels = [f"{d} | FPR {a:.1%}" for d in detectors for a in alphas]
    fig, ax = plt.subplots(figsize=(7, max(2.5, len(labels)*.45)))
    ax.imshow(np.ones((len(labels), 2)), cmap="Blues", vmin=0, vmax=1.5)
    ax.set_xticks([0, 1], ["Tetap", "Seimbang"])
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(2): ax.text(j, i, "Uji", ha="center", va="center")
    ax.set_title("Matriks skenario eksperimen")
    _save(fig, path)


def data_counts(df: pd.DataFrame, path: Path) -> None:
    c = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    c = c.reindex(["design", "calibration", "test"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    c.rename(columns={0: "Manusia", 1: "AI"}).plot.bar(ax=ax, color=["#257b78", "#d08542"])
    ax.set(xlabel="Bagian data", ylabel="Jumlah teks", title="Pembagian data")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, path)


def token_lengths(df: pd.DataFrame, column: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, name, color in [(0, "Manusia", "#257b78"), (1, "AI", "#d08542")]:
        data = df.loc[df.label == label, column]
        if not data.empty:
            ax.hist(data, bins=30, alpha=.5, density=True, label=name, color=color)
    ax.set(xlabel="Jumlah token", ylabel="Kepadatan", title="Distribusi panjang teks")
    ax.legend()
    _save(fig, path)


def calibration_scores(df: pd.DataFrame, column: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df.loc[df.split == "calibration", column], bins=30, color="#257b78")
    ax.set(xlabel="Skor detektor (tinggi = AI)", ylabel="Jumlah teks manusia",
           title="Skor kalibrasi manusia")
    _save(fig, path)


def bin_counts(rows: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    for ax, method in zip(axes, ("fixed", "balanced")):
        part = rows[rows.method == method].sort_values("bin")
        ax.bar(part.bin.astype(str), part.n_cal, color="#416f90" if method == "fixed" else "#2d8d80")
        ax.set(ylabel="Teks kalibrasi", title=f"Kelompok {method}")
    axes[-1].set_xlabel("Indeks kelompok")
    _save(fig, path)


def bin_widths(rows: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    for ax, method in zip(axes, ("fixed", "balanced")):
        part = rows[rows.method == method].sort_values("bin")
        ax.bar(part.bin.astype(str), part.upper - part.lower,
               color="#416f90" if method == "fixed" else "#2d8d80")
        ax.set(ylabel="Lebar (token)", title=f"Rentang {method}")
    axes[-1].set_xlabel("Indeks kelompok")
    _save(fig, path)


def threshold_steps(rows: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for method, color in (("fixed", "#416f90"), ("balanced", "#2d8d80")):
        part = rows[rows.method == method].sort_values("bin")
        y = part.threshold.replace([np.inf, -np.inf], np.nan)
        ax.step(part.lower, y, where="post", label=method, color=color)
        ax.scatter(part.lower[y.isna()], [0]*sum(y.isna()), marker="x", color=color,
                   label=f"{method}: tanpa ambang" if y.isna().any() else None)
    ax.set(xlabel="Panjang token (batas bawah)", ylabel="Ambang skor",
           title="Ambang konformal per kelompok")
    ax.legend()
    _save(fig, path)


def score_vs_threshold(preds: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, method in zip(axes, ("fixed", "balanced")):
        sub = preds[preds.method == method].head(90).sort_values("length")
        ax.scatter(sub.length, sub.score, c=sub.label.map({0: "#257b78", 1: "#d08542"}),
                   s=16, alpha=.75, label="Skor")
        finite = sub[np.isfinite(sub.threshold)]
        ax.step(finite.length, finite.threshold, where="post", color="black", label="Ambang")
        ax.set(xlabel="Panjang token", title=method)
    axes[0].set_ylabel("Skor dan ambang")
    axes[1].legend(loc="best")
    _save(fig, path)


def confusion_matrices(preds: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7))
    for ax, method in zip(axes, ("fixed", "balanced")):
        sub = preds[preds.method == method]
        matrix = np.array([[np.sum((sub.label == y) & (sub.prediction == p))
                            for p in (0, 1)] for y in (0, 1)])
        ax.imshow(matrix, cmap="Blues")
        for y in (0, 1):
            for p in (0, 1): ax.text(p, y, str(matrix[y, p]), ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Manusia", "AI"],
               yticklabels=["Manusia", "AI"], xlabel="Prediksi", ylabel="Label", title=method)
    _save(fig, path)


def test_score_distributions(preds: pd.DataFrame, path: Path) -> None:
    sub = preds[preds.method == "fixed"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, name, color in [(0, "Manusia", "#257b78"), (1, "AI", "#d08542")]:
        ax.hist(sub.loc[sub.label == label, "score"], bins=35,
                alpha=.55, density=True, label=name, color=color)
    ax.set(xlabel="Skor detektor", ylabel="Kepadatan",
           title="Distribusi skor uji setelah metode dibekukan")
    ax.legend()
    _save(fig, path)


def metric_comparison(summary: pd.DataFrame, alpha: float, path: Path) -> None:
    sub = summary[np.isclose(summary.alpha, alpha)]
    means = sub.groupby(["detector", "method"])[["fpr", "tpr", "f1"]].mean()
    detectors = list(dict.fromkeys(sub.detector))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(detectors))
    for ax, metric in zip(axes, ("fpr", "tpr", "f1")):
        for offset, method, color in ((-.18, "fixed", "#416f90"), (.18, "balanced", "#2d8d80")):
            values = [means.loc[(d, method), metric] for d in detectors]
            ax.bar(x+offset, values, width=.36, label=method, color=color)
        if metric == "fpr": ax.axhline(alpha, color="black", ls="--", lw=1, label="Target")
        ax.set(xticks=x, xticklabels=detectors, title=metric.upper(), ylabel="Proporsi")
        ax.tick_params(axis="x", rotation=25)
    axes[0].legend()
    _save(fig, path)


def by_length(rows: pd.DataFrame, detector: str, alpha: float, path: Path) -> None:
    part = rows[(rows.detector == detector) & np.isclose(rows.alpha, alpha)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric in zip(axes, ("fpr", "tpr")):
        for method, color in (("fixed", "#416f90"), ("balanced", "#2d8d80")):
            s = part[part.method == method].sort_values("bin")
            ax.plot(s.lower, s[metric], "o-", label=method, color=color)
        ax.set(xlabel="Batas bawah panjang token", ylabel=metric.upper(), title=f"{metric.upper()} per rentang")
    axes[0].legend()
    _save(fig, path)


def seed_variation(summary: pd.DataFrame, alpha: float, path: Path) -> None:
    sub = summary[np.isclose(summary.alpha, alpha)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric in zip(axes, ("fpr", "tpr")):
        for (detector, method), part in sub.groupby(["detector", "method"]):
            ax.plot(part.seed, part[metric], "o-", label=f"{detector}/{method}", alpha=.8)
        ax.set(xlabel="Seed", ylabel=metric.upper(), title=f"Variasi {metric.upper()}")
    axes[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
    _save(fig, path)
