"""Input checks and reproducible, disjoint splits."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


DETECTORS = ("binoculars", "logrank", "likelihood")


def read_scored_csv(path: str, detectors: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"id", "text", "label"}
    for detector in detectors:
        required.update({f"score_{detector}", f"length_{detector}"})
    absent = required - set(df.columns)
    if absent:
        raise ValueError(f"Missing CSV columns: {sorted(absent)}")
    if df.id.isna().any() or df.id.duplicated().any():
        raise ValueError("Each text must have a unique, nonempty id")
    if df.text.isna().any() or df.text.astype(str).str.strip().eq("").any():
        raise ValueError("Empty text found")
    df["label"] = df.label.map({"human": 0, "ai": 1, "0": 0, "1": 1, 0: 0, 1: 1})
    if df.label.isna().any():
        raise ValueError("label must be 'human'/'ai' or 0/1")
    df["label"] = df.label.astype(int)
    hashes = df.text.astype(str).str.strip().map(
        lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest())
    if hashes.duplicated().any():
        raise ValueError("Duplicate exact texts found; deduplicate before splitting")
    for detector in detectors:
        s, l = f"score_{detector}", f"length_{detector}"
        df[s] = pd.to_numeric(df[s], errors="raise")
        df[l] = pd.to_numeric(df[l], errors="raise")
        if not np.isfinite(df[s].to_numpy()).all():
            raise ValueError(f"Nonfinite scores in {s}")
        if df[l].isna().any() or (df[l] < 2).any() or (df[l] % 1 != 0).any():
            raise ValueError(f"{l} must have integer token lengths >=2")
        df[l] = df[l].astype(int)
    if "split" in df:
        if not set(df.split.dropna().unique()) <= {"design", "calibration", "test"}:
            raise ValueError("split must be design, calibration, or test")
        if df.split.isna().any():
            raise ValueError("Some split values are missing")
        if "group_id" in df:
            if df.group_id.isna().any():
                raise ValueError("group_id cannot be empty")
            if df.groupby("group_id").split.nunique().max() > 1:
                raise ValueError("Related group_id values span splits")
    elif "group_id" in df:
        raise ValueError("Provide a preassigned split when group_id is present")
    return df


def split_data(df: pd.DataFrame, seed: int, n_design: int, n_cal: int,
               n_test_human: int, n_test_ai: int) -> pd.DataFrame:
    if "split" in df:
        result = df.copy()
        expectations = {
            ("design", 0): n_design, ("calibration", 0): n_cal,
            ("test", 0): n_test_human, ("test", 1): n_test_ai,
        }
        for (part, label), expected in expectations.items():
            actual = len(result[(result.split == part) & (result.label == label)])
            if actual != expected:
                raise ValueError(f"Expected exactly {expected} {part} label={label}, have {actual}")
        if len(result[(result.split != "test") & (result.label == 1)]):
            raise ValueError("Design and calibration splits must contain only human texts")
        return result
    rng = np.random.default_rng(seed)
    h = rng.permutation(df.index[df.label == 0].to_numpy())
    a = rng.permutation(df.index[df.label == 1].to_numpy())
    if len(h) < n_design + n_cal + n_test_human or len(a) < n_test_ai:
        raise ValueError("Insufficient texts for requested split sizes")
    result = df.loc[np.r_[h[:n_design+n_cal+n_test_human], a[:n_test_ai]]].copy()
    result["split"] = ""
    result.loc[h[:n_design], "split"] = "design"
    result.loc[h[n_design:n_design+n_cal], "split"] = "calibration"
    result.loc[h[n_design+n_cal:n_design+n_cal+n_test_human], "split"] = "test"
    result.loc[a[:n_test_ai], "split"] = "test"
    return result
