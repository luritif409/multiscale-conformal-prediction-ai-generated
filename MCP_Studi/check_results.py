"""Verify data provenance and create manuscript exhibits from the saved results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .study import OLD, OUT, RAW, PREDICTORS, budget, digest, table


def audit_source():
    source = Path.home() / ".cache/huggingface/hub/datasets--yaful--MAGE/snapshots"
    snapshot = source / "342663f0a2b775455c023f5d36a1341ff0ec5402"
    raw = pd.read_csv(RAW)
    membership = pd.read_csv(OUT / "split_membership.csv")
    raw = raw.merge(membership[["id", "cohort"]], how="left", on="id")
    raw["cohort"] = raw.cohort.fillna("unused_parent_train")
    audit_rows = []
    for name in ("train", "test"):
        expected = raw.loc[raw.split.eq("test").eq(name == "test")].copy()
        looking_for = set(expected.text.str.strip())
        matches = []
        for chunk in pd.read_csv(snapshot / f"{name}.csv", usecols=["text", "label", "src"], chunksize=10_000):
            chunk["text"] = chunk.text.str.strip()
            matches.append(chunk.loc[chunk.text.isin(looking_for)])
        observed = pd.concat(matches).drop_duplicates("text", keep="first")
        observed["label"] = observed.label.map({1: "human", 0: "ai"})
        joined = expected.merge(observed, on=["text", "label"], how="left", validate="one_to_one")
        audit_rows.append(joined[["id", "label", "split", "cohort", "src"]].assign(source_partition=name))
    audit = pd.concat(audit_rows, ignore_index=True).sort_values("id")
    if audit.src.isna().any():
        raise ValueError(f"{audit.src.isna().sum()} local samples lack a source text-and-label match")
    table("source_composition", audit.groupby(["source_partition", "split", "cohort", "label", "src"],
                                              as_index=False).size())
    humans = audit.loc[audit.label.eq("human")].groupby(["split", "cohort"]).src.value_counts(normalize=True)
    cal = humans.loc[("calibration", "design_cal")]
    held = humans.loc[("test", "holdout")]
    tv = float(cal.subtract(held, fill_value=0).abs().sum() / 2)
    provenance = json.loads((OUT.parent / "teks_MAGE_asli_5000.csv.provenance.json").read_text())
    assert set(provenance["selected_original_ids"]) == set(pd.read_csv(OLD, usecols=["id"]).id)
    assert provenance["source_sha256"] == digest(RAW)
    result = dict(matched_text_and_label=len(audit), snapshot=snapshot.name,
                  source_file_sha256={name: digest(snapshot / f"{name}.csv") for name in ("train", "test")},
                  human_source_total_variation_calibration_vs_holdout=tv)
    (OUT / "source_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


def verify_metrics(tag):
    metrics = pd.read_csv(OUT / f"evaluation_{tag}.csv")
    samples = pd.read_csv(OUT / f"sample_results_{tag}.csv")
    fit = samples.loc[samples.split.eq("test")].copy()
    assert fit.prediction.notna().all() and samples.loc[samples.split.ne("test"), "prediction"].isna().all()
    np.testing.assert_array_equal(fit.prediction, fit.score.gt(fit.threshold))
    assert (samples.n_scored_tokens == samples.n_input_tokens - 1).all()
    assert (samples.n_input_tokens <= samples.length_group).all()
    reference_cols = ["predictor", "scoring", "grouping", "alpha"]
    for key, s in fit.groupby(reference_cols):
        row = metrics.set_index(reference_cols).loc[key]
        assert s.id.is_unique and len(s) == row.n_test
        for name, label, pred in (("tp", 1, 1), ("tn", 0, 0), ("fp", 0, 1), ("fn", 1, 0)):
            assert int(s.label.eq(label).mul(s.prediction.eq(pred)).sum()) == row[name]
        np.testing.assert_allclose([row.fpr, row.tpr, row.f1],
            [row.fp/(row.fp+row.tn), row.tp/(row.tp+row.fn), 2*row.tp/(2*row.tp+row.fp+row.fn)])
    if tag != "cache":
        raw_scores = pd.concat([pd.read_csv(OUT / f"scores_{k}.csv")
                                for k in ("design_cal", tag)])
        np.testing.assert_array_equal(raw_scores.n_input_full, raw_scores.length_group)
        np.testing.assert_array_equal(raw_scores.n_input_adaptive, budget(raw_scores.length_group))
        same = raw_scores.n_input_adaptive.eq(raw_scores.n_input_full)
        for predictor in PREDICTORS:
            np.testing.assert_array_equal(raw_scores.loc[same, f"{predictor}_full"],
                                          raw_scores.loc[same, f"{predictor}_adaptive"])
        full_scores = fit.loc[fit.scoring.eq("full")]
        score_sets = full_scores.groupby(["predictor", "id"])["score"].nunique()
        assert score_sets.eq(1).all()
        adaptive = metrics.loc[metrics.scoring.eq("adaptive")].copy()
        matched = metrics.loc[metrics.scoring.eq("full"), ["predictor", "grouping", "alpha", "fpr", "tpr", "f1"]]
        joined = adaptive.merge(matched, on=["predictor", "grouping", "alpha"],
                                suffixes=("_adaptive", "_full"), validate="one_to_one")
        for m in ("fpr", "tpr", "f1"):
            joined[f"delta_{m}_matched_pp"] = 100 * (joined[f"{m}_adaptive"] - joined[f"{m}_full"])
        keep = ["predictor", "alpha", "grouping", "n_test", "fpr_full", "fpr_adaptive", "delta_fpr_matched_pp",
                "tpr_full", "tpr_adaptive", "delta_tpr_matched_pp", "f1_full", "f1_adaptive", "delta_f1_matched_pp"]
        table(f"adaptive_score_effect_{tag}", joined[keep])
    if tag == "cache":
        archived = pd.read_csv(OUT.parent / "hasil_MAGE_LM_5000/summary.csv")
        methods = {"fixed100": "fixed", "quantile6": "balanced"}
        matching = metrics.loc[metrics.grouping.isin(methods)].rename(columns={"predictor": "detector"})
        matching["method"] = matching.grouping.map(methods)
        cols = ["tp", "tn", "fp", "fn", "fpr", "tpr", "f1"]
        checked = archived.merge(matching, on=["detector", "method", "alpha"], validate="one_to_one")
        assert len(checked) == len(archived)
        np.testing.assert_allclose(checked[[k+"_x" for k in cols]], checked[[k+"_y" for k in cols]])
    print(f"{tag}: verified {len(metrics)} summary rows from {len(fit):,} test decisions")
    return metrics


def chart(frame, tag, lang):
    labels = {
        ("full", "fixed75"): ("Fixed 75", "Tetap 75", "v", "#72777b"),
        ("full", "fixed100"): ("Fixed 100", "Tetap 100", "o", "#152d49"),
        ("full", "fixed150"): ("Fixed 150", "Tetap 150", "^", "#72777b"),
        ("full", "quantile6"): ("Quantile 6", "Kuantil 6", "s", "#116856"),
        ("adaptive", "fixed100"): ("Prefix + fixed 100", "Prefiks + tetap 100", "D", "#9c471d"),
        ("adaptive", "quantile6"): ("Prefix + quantile 6", "Prefiks + kuantil 6", "P", "#6a487d"),
    }
    en = lang == "en"
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.65), sharex=True, sharey=True)
    fpr_min = max(0, min(frame.fpr.min() * 100 - .12, .36))
    fpr_max = max(1.13, frame.fpr.max() * 100 + .12)
    tpr_min = max(0, frame.tpr.min() * 100 - 2)
    tpr_max = frame.tpr.max() * 100 + 2
    handles = {}
    for i, pred in enumerate(PREDICTORS):
        for ax, a in zip(axes[i], [.01, .005]):
            sel = frame.loc[frame.predictor.eq(pred) & frame.alpha.eq(a)]
            ax.axvline(100*a, color="#747474", lw=1.0, linestyle="--")
            ax.grid(lw=.5, alpha=.35)
            for row in sel.itertuples():
                en_label, id_label, marker, color = labels[(row.scoring, row.grouping)]
                obj = ax.scatter(row.fpr*100, row.tpr*100, marker=marker, s=35, linewidths=.8,
                                 color=color, facecolors="none", zorder=4)
                handles[en_label if en else id_label] = obj
            ax.set_title(f"{'Likelihood' if pred == 'likelihood' else 'Log-rank'}   α = {100*a:g}%", fontsize=9)
            ax.set(xlim=(fpr_min, fpr_max), ylim=(tpr_min, tpr_max))
            ax.tick_params(labelsize=8)
    axes[0, 0].set_ylabel("TPR (%)", fontsize=9)
    axes[1, 0].set_ylabel("TPR (%)", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Empirical FPR (%)" if en else "FPR empiris (%)", fontsize=9)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncols=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.11, right=.98, top=.92, bottom=.24, hspace=.42, wspace=.13)
    fig.savefig(OUT / f"fpr_tpr_{tag}_{lang}.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "source" in sys.argv:
        audit_source()
    for tag in ("cache", "holdout", "historical"):
        if (OUT / f"evaluation_{tag}.csv").exists():
            data = verify_metrics(tag)
            for lang in ("en", "id"):
                chart(data, tag, lang)

