"""Paired MCP study on the archived MAGE split and a disjoint test cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mcpstudy.calibration import balanced_bins, fixed_bins, predict, thresholds_by_bin
from mcpstudy.data import read_scored_csv, split_data
from mcpstudy.pipeline import _metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "MCP_Studi"
OLD = ROOT / "skor_MAGE_LM_5000.csv"
RAW = ROOT / "teks_MAGE_asli_10000.csv"
SPEC = OUT / "protocol.json"
PREDICTORS = ("likelihood", "logrank")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name, frame):
    path = OUT / f"{name}.csv"
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def load_protocol():
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    for name, expected in spec["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Unexpected input hash: {name}")
    return spec


def cohorts():
    old = split_data(read_scored_csv(str(OLD), PREDICTORS), 42, 500, 2000, 1250, 1250)
    full = pd.read_csv(RAW).assign(label=lambda df: df.label.map({"human": 0, "ai": 1}))
    if not full.id.is_unique or full.text.str.strip().duplicated().any():
        raise ValueError("Duplicate IDs or stripped text in the parent dataset")
    cols = ["id", "text", "label", "split"]
    pd.testing.assert_frame_equal(old[cols].sort_values("id").reset_index(drop=True),
                                  full.loc[full.id.isin(old.id), cols].sort_values("id").reset_index(drop=True))
    fresh = full.loc[full.split.eq("test") & ~full.id.isin(old.id), cols].copy()
    assert len(fresh) == 2500 and fresh.label.value_counts().to_dict() == {0: 1250, 1: 1250}
    design_cal = old.loc[old.split.ne("test"), cols].copy()
    historical = old.loc[old.split.eq("test"), cols].copy()
    table("split_membership", pd.concat([
        frame[["id", "label", "split"]].assign(cohort=key)
        for key, frame in (("design_cal", design_cal), ("holdout", fresh), ("historical", historical))
    ]))
    return old, {"design_cal": design_cal, "holdout": fresh, "historical": historical}


def budget(length):
    """The prefix is identical for short inputs and grows sublinearly thereafter."""
    return np.minimum(length, np.ceil(np.sqrt(128 * length)).astype(int))


def score(cohort, device, dtype, batch_size, smoke=False):
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = load_protocol()
    old, parts = cohorts()
    frame = parts[cohort].copy()
    if smoke:
        # Match cache rows with short, medium and right-censored grouping lengths.
        frame = frame.loc[frame.id.isin(old.id)].merge(old[["id", "length_logrank"]], on="id")
        frame = pd.concat([x.head(3) for _, x in frame.groupby(
            pd.cut(frame.length_logrank, [0, 128, 256, 511, 512]), observed=True)])
    device_label = device.replace(":", "_")
    target = f"smoke_scores_{device_label}_{dtype}" if smoke else f"scores_{cohort}"
    metadata = OUT / f"{target}.json"
    params = {"protocol_sha256": digest(SPEC), "device": device, "dtype": dtype,
              "batch_size": batch_size, "torch": torch.__version__,
              "model": spec["model"], "revision": spec["revision"], "cohort": cohort}
    working = OUT / f"{target}.progress.csv"
    score_path = OUT / f"{target}.csv"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")) != params:
        raise ValueError(f"Scoring configuration changed for {target}")
    metadata.write_text(json.dumps(params, indent=2), encoding="utf-8")
    if score_path.exists():
        assert set(pd.read_csv(score_path).id) == set(frame.id)
        return
    if device == "cpu":
        torch.set_num_threads(8)
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"],
                                              local_files_only=True)
    runtime = f"PyTorch {torch.__version__}"
    model = AutoModelForCausalLM.from_pretrained(
        spec["model"], revision=spec["revision"], local_files_only=True,
        dtype=getattr(torch, dtype), attn_implementation="sdpa").eval().to(device)
    print(f"Loaded {spec['model']} on {device} ({dtype}, {runtime}) in {time.monotonic() - start:.1f}s",
          flush=True)
    tokens = tokenizer(frame.text.tolist(), add_special_tokens=False, max_length=512,
                       truncation=True, verbose=False).input_ids
    frame["tokens"] = tokens
    frame["length_group"] = frame.tokens.map(len)
    if frame.length_group.min() < 2:
        raise ValueError("All documents must contain at least two tokens")
    expected = frame.loc[frame.id.isin(old.id)].set_index("id").length_group
    cached = old.set_index("id").loc[expected.index]
    np.testing.assert_array_equal(cached.length_logrank, expected)
    np.testing.assert_array_equal(cached.length_likelihood, expected)
    frame = frame.sort_values(["length_group", "id"])
    done = pd.read_csv(working) if working.exists() else pd.DataFrame()
    pending = frame.loc[~frame.id.isin(done.id)] if not done.empty else frame
    rows = done.to_dict("records")
    frame_cols = ["id", "label", "split", "length_group", "tokens"]
    with torch.inference_mode():
        for offset in range(0, len(pending), batch_size):
            group = list(pending.iloc[offset:offset + batch_size][frame_cols].itertuples(index=False))
            sizes = np.array([r.length_group for r in group])
            # Right padding cannot affect any retained position of this causal model.
            aligned = (int(sizes.max()) + 7) // 8 * 8
            ids = np.asarray([r.tokens + [0] * (aligned - len(r.tokens))
                              for r in group], dtype=np.int64)
            ids = torch.as_tensor(ids, device=device)
            hidden = model.transformer(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
            targets = ids[:, 1:]
            # Chunk only the vocabulary projection's positions to limit peak memory.
            logprob, logrank = [], []
            for first in range(0, targets.shape[1], 64):
                logits = model.lm_head(hidden[:, first:first + 64]).float()
                wanted = targets[:, first:first + 64, None]
                chosen = logits.gather(-1, wanted)
                logprob.append(chosen.squeeze(-1) - torch.logsumexp(logits, dim=-1))
                ranks = (logits > chosen).sum(dim=-1).float() + 1
                logrank.append(-ranks.log())
            values = [torch.cat(parts, dim=-1).cpu().numpy() for parts in (logprob, logrank)]
            for j, sample in enumerate(group):
                length, short = int(sizes[j]), int(budget(sizes[j]))
                row = dict(id=sample.id, label=sample.label, split=sample.split,
                           length_group=length, n_input_full=length, n_input_adaptive=short)
                for name, value in zip(PREDICTORS, values):
                    row[f"{name}_full"] = float(np.mean(value[j, :length - 1], dtype=np.float64))
                    row[f"{name}_adaptive"] = float(np.mean(value[j, :short - 1], dtype=np.float64))
                rows.append(row)
            if (offset // batch_size + 1) % 20 == 0 or len(rows) == len(frame):
                saved = pd.DataFrame(rows).sort_values("id")
                table(f"{target}.progress", saved)
                print(f"{cohort}: {len(rows)}/{len(frame)} after {time.monotonic() - start:.1f}s",
                      flush=True)
    table(target, pd.DataFrame(rows).sort_values("id"))
    if working.exists():
        working.unlink()
    if smoke:
        merged = pd.DataFrame(rows).merge(old, on="id")
        for name in PREDICTORS:
            print(f"{name} max absolute difference from CPU cache: "
                  f"{abs(merged[f'{name}_full'] - merged[f'score_{name}']).max():.6f}", flush=True)


def bins_for(design, name):
    if name == "quantile6":
        return balanced_bins(design.length_group.to_numpy(), 6, 512)
    return fixed_bins(512, int(name.removeprefix("fixed")))


def configurations(spec, cached=False):
    for config in spec["configurations"]:
        if not cached or config[0] == "full":
            yield tuple(config)


def training_thresholds(training, spec, cached=False):
    design, cal = (training.loc[training.split.eq(p)] for p in ("design", "calibration"))
    rows = []
    for scheme, grouping in configurations(spec, cached):
        b = bins_for(design, grouping)
        for detector in PREDICTORS:
            for alpha in spec["alphas"]:
                thresholds, counts = thresholds_by_bin(
                    cal[f"{detector}_{scheme}"].to_numpy(), cal.length_group.to_numpy(), b, alpha)
                for j, (n, threshold) in enumerate(zip(counts, thresholds)):
                    rank = int(np.ceil((n + 1) * (1 - alpha)))
                    assert np.isfinite(threshold) == (n >= round(1 / alpha) - 1)
                    rows.append(dict(seed=42, predictor=detector, scoring=scheme, grouping=grouping,
                                     alpha=alpha, bin=j, lower=b.edges[j], upper_exclusive=b.edges[j+1],
                                     n_design=int((b.assign(design.length_group.to_numpy()) == j).sum()),
                                     n_cal=n, rank=rank, threshold=threshold))
    return pd.DataFrame(rows)


def evaluate(training, test, thresholds, tag):
    keys = ["predictor", "scoring", "grouping", "alpha"]
    summary, by_bin, samples = [], [], []
    combined = pd.concat([training, test], ignore_index=True)
    for (det, scheme, group, alpha), limits in thresholds.groupby(keys, sort=False):
        limits = limits.sort_values("bin")
        design = training.loc[training.split.eq("design")]
        bins = bins_for(design, group)
        np.testing.assert_array_equal(bins.edges, [*limits.lower, limits.upper_exclusive.iloc[-1]])
        selected = combined[["id", "label", "split", "length_group"]].copy()
        selected = selected.assign(cohort=tag, seed=42, predictor=det, scoring=scheme,
                                   grouping=group, alpha=alpha, score=combined[f"{det}_{scheme}"],
                                   n_input_tokens=combined[f"n_input_{scheme}"])
        selected["n_scored_tokens"] = selected.n_input_tokens - 1
        selected["bin"] = bins.assign(selected.length_group.to_numpy())
        selected["threshold"] = limits.threshold.to_numpy()[selected.bin]
        selected["prediction"] = pd.Series(pd.NA, index=selected.index, dtype="Int64")
        mask = selected.split.eq("test")
        preds, _, _ = predict(selected.loc[mask, "score"].to_numpy(),
                             selected.loc[mask, "length_group"].to_numpy(), bins,
                             limits.threshold.to_numpy())
        selected.loc[mask, "prediction"] = preds
        held = selected.loc[mask]
        common = dict(cohort=tag, seed=42, predictor=det, scoring=scheme, grouping=group, alpha=alpha)
        summary.append(dict(**common, n_test=len(held), n_human=int(held.label.eq(0).sum()),
                            n_ai=int(held.label.eq(1).sum()), min_n_cal=limits.n_cal.min(),
                            bins=len(limits), infinite_bins=int(np.isinf(limits.threshold).sum()),
                            **_metrics(held.label, preds)))
        for j, use in held.groupby("bin"):
            by_bin.append(dict(**common, bin=j, n_test=len(use),
                               **_metrics(use.label, use.prediction.astype(int))))
        samples.append(selected)
    result = pd.DataFrame(summary)
    ref = result.loc[result.scoring.eq("full") & result.grouping.eq("fixed100"),
                     ["predictor", "alpha", "fpr", "tpr"]]
    result = result.merge(ref, on=["predictor", "alpha"], suffixes=("", "_baseline"))
    result["delta_fpr_pp"] = 100 * (result.fpr - result.fpr_baseline)
    result["delta_tpr_pp"] = 100 * (result.tpr - result.tpr_baseline)
    result["meets_empirical_target"] = result.fpr <= result.alpha
    table(f"evaluation_{tag}", result)
    table(f"metrics_by_bin_{tag}", pd.DataFrame(by_bin))
    table(f"sample_results_{tag}", pd.concat(samples, ignore_index=True))
    print(result.to_string(index=False), flush=True)


def legacy(spec):
    old, _ = cohorts()
    frame = old[["id", "label", "split"]].assign(
        length_group=old.length_logrank, n_input_full=old.length_logrank,
        likelihood_full=old.score_likelihood, logrank_full=old.score_logrank)
    train = frame.loc[frame.split.ne("test")]
    test = frame.loc[frame.split.eq("test")]
    thresholds = training_thresholds(train, spec, cached=True)
    table("thresholds_cache", thresholds)
    evaluate(train, test, thresholds, "cache")


def freeze(spec):
    training = pd.read_csv(OUT / "scores_design_cal.csv")
    if set(training.split) != {"design", "calibration"} or len(training) != 2500:
        raise ValueError("Invalid design/calibration score file")
    table("thresholds_frozen", training_thresholds(training, spec))
    path = OUT / "thresholds_frozen.json"
    record = {"thresholds_sha256": digest(OUT / "thresholds_frozen.csv"),
              "training_scores_sha256": digest(OUT / "scores_design_cal.csv"),
              "protocol_sha256": digest(SPEC)}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def final(spec, tag):
    file = OUT / "thresholds_frozen.csv"
    record = json.loads((OUT / "thresholds_frozen.json").read_text(encoding="utf-8"))
    assert digest(file) == record["thresholds_sha256"]
    assert digest(SPEC) == record["protocol_sha256"]
    train_path = OUT / "scores_design_cal.csv"
    assert digest(train_path) == record["training_scores_sha256"]
    train_settings = json.loads((OUT / "scores_design_cal.json").read_text(encoding="utf-8"))
    test_settings = json.loads((OUT / f"scores_{tag}.json").read_text(encoding="utf-8"))
    assert train_settings | {"cohort": tag} == test_settings
    test = pd.read_csv(OUT / f"scores_{tag}.csv")
    _, expected = cohorts()
    assert len(test) == 2500 and set(test.id) == set(expected[tag].id)
    evaluate(pd.read_csv(train_path), test, pd.read_csv(file), tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("score", "legacy", "freeze", "evaluate"))
    p.add_argument("--cohort", choices=("design_cal", "holdout", "historical"), default="design_cal")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--batch-size", default=8, type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    spec = load_protocol()
    if a.action == "score":
        if not a.smoke and a.cohort != "design_cal" and not (OUT / "thresholds_frozen.json").exists():
            raise ValueError("Freeze thresholds before opening the test cohort")
        score(a.cohort, a.device, a.dtype, a.batch_size, a.smoke)
    elif a.action == "legacy":
        legacy(spec)
    elif a.action == "freeze":
        freeze(spec)
    else:
        if a.cohort == "design_cal":
            p.error("Evaluation requires --cohort holdout or --cohort historical")
        final(spec, a.cohort)


