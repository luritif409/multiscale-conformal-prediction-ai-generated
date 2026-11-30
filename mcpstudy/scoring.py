"""Optional model scoring. All exported scores increase toward 'AI'.

Model weights are never updated. Binoculars uses its authors' implementation
to avoid accidentally changing its cross-perplexity or tokenizer conventions.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd


def score_lm(texts: list[str], model_id: str, max_tokens: int, device: str,
             progress: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()
    nll_scores, ranks, lengths = [], [], []
    with torch.inference_mode():
        for idx, text in enumerate(texts, 1):
            ids = tokenizer(text, truncation=True, max_length=max_tokens,
                            return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            if ids.shape[1] < 2:
                raise ValueError(f"Text {idx} has fewer than two tokens")
            logits = model(ids).logits[:, :-1, :]
            targets = ids[:, 1:]
            logp = torch.log_softmax(logits, dim=-1)
            selected = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            # A more likely next token has higher score (negative mean NLL).
            nll_scores.append(float(selected.mean().item()))
            # log-rank: lower token rank is more AI-like; negate mean log-rank.
            target_logits = logits.gather(-1, targets.unsqueeze(-1))
            rank = (logits > target_logits).sum(-1).float() + 1
            ranks.append(float(-torch.log(rank).mean().item()))
            lengths.append(int(ids.shape[1]))
            if idx % progress == 0:
                print(f"LM scored {idx}/{len(texts)}")
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.array(nll_scores), np.array(ranks), np.array(lengths)


def score_binoculars(texts: list[str], observer: str, performer: str,
                     max_tokens: int, use_bfloat16: bool,
                     progress: int = 100) -> tuple[np.ndarray, np.ndarray]:
    try:
        from binoculars import Binoculars
    except ImportError as exc:
        raise RuntimeError("Install the official Binoculars package; see README") from exc
    bino = Binoculars(observer_name_or_path=observer,
                     performer_name_or_path=performer,
                     max_token_observed=max_tokens,
                     use_bfloat16=use_bfloat16)
    values, lengths = [], []
    for idx, text in enumerate(texts, 1):
        length = len(bino.tokenizer(text, truncation=True, max_length=max_tokens,
                                    add_special_tokens=True).input_ids)
        if length < 2:
            raise ValueError(f"Text {idx} has fewer than two tokens")
        raw = float(bino.compute_score(text))
        # Official Binoculars: lower raw score is more AI-like.
        values.append(-raw)
        lengths.append(length)
        if idx % progress == 0:
            print(f"Binoculars scored {idx}/{len(texts)}")
    return np.asarray(values), np.asarray(lengths)


def score_csv(input_path: str, output_path: str, detectors: tuple[str, ...],
              lm_model: str, observer: str, performer: str, max_tokens: int,
              device: str, use_bfloat16: bool) -> None:
    df = pd.read_csv(input_path)
    if not {"id", "text", "label"} <= set(df):
        raise ValueError("Input CSV requires id,text,label")
    if df.id.isna().any() or df.id.duplicated().any() or df.text.isna().any():
        raise ValueError("IDs must be unique and neither ID nor text may be empty")
    if df.text.astype(str).str.strip().eq("").any():
        raise ValueError("Empty text found")
    texts = df.text.astype(str).tolist()
    if "likelihood" in detectors or "logrank" in detectors:
        likelihood, logrank, lengths = score_lm(texts, lm_model, max_tokens, device)
        for name, values in (("likelihood", likelihood), ("logrank", logrank)):
            if name in detectors:
                df[f"score_{name}"] = values
                df[f"length_{name}"] = lengths
    if "binoculars" in detectors:
        values, lengths = score_binoculars(texts, observer, performer,
                                            max_tokens, use_bfloat16)
        df["score_binoculars"] = values
        df["length_binoculars"] = lengths
    df.to_csv(output_path, index=False)
    metadata = {"detectors": detectors, "lm_model": lm_model,
                "binoculars_observer": observer, "binoculars_performer": performer,
                "max_tokens": max_tokens, "device_for_lm": device,
                "binoculars_bfloat16": use_bfloat16,
                "score_convention": "higher means more AI-like",
                "binoculars_implementation": "official ahans30/Binoculars"}
    Path(str(output_path) + ".metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
