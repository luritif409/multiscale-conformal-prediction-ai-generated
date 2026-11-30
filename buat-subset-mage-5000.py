"""Create a reproducible 5,000-text MAGE subset from the existing 10,000 CSV.

Run: python buat-subset-mage-5000.py
The original CSV is never modified; each original id and split is preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "teks_MAGE_asli_10000.csv"
OUTPUT = PROJECT / "teks_MAGE_asli_5000.csv"
ORIGINAL = {("design", "human"): 1000,
            ("calibration", "human"): 4000,
            ("test", "human"): 2500,
            ("test", "ai"): 2500}
SUBSET = {("design", "human"): 500,
          ("calibration", "human"): 2000,
          ("test", "human"): 1250,
          ("test", "ai"): 1250}


def build_subset(source_path: Path, output_path: Path, seed: int = 42) -> pd.DataFrame:
    if output_path.exists():
        raise FileExistsError(f"Output sudah ada, tidak akan ditimpa: {output_path}")
    source = pd.read_csv(source_path)
    if list(source.columns) != ["id", "text", "label", "split"]:
        raise ValueError("CSV sumber harus memiliki kolom id,text,label,split")
    counts = source.groupby(["split", "label"]).size().to_dict()
    if counts != ORIGINAL:
        raise ValueError(f"Pembagian data sumber tidak sesuai: {counts}")
    if (source.isna().any().any() or source.id.duplicated().any() or
            source.text.duplicated().any() or source.text.astype(str).str.strip().eq("").any()):
        raise ValueError("CSV sumber berisi data kosong atau duplikat")

    parts = []
    for (split, label), count in SUBSET.items():
        group = source[(source["split"] == split) & (source["label"] == label)]
        parts.append(group.sample(n=count, random_state=seed))
    subset = pd.concat(parts, ignore_index=True).sort_values("id").reset_index(drop=True)
    if subset.groupby(["split", "label"]).size().to_dict() != SUBSET:
        raise AssertionError("Pembagian subset tidak sesuai")

    metadata_path = Path(str(output_path) + ".provenance.json")
    digest = hashlib.sha256()
    with source_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    metadata = {"source_file": source_path.name, "source_sha256": digest.hexdigest(),
                "seed": seed, "selected_original_ids": subset.id.tolist(),
                "split_counts": {f"{part}/{label}": count
                                 for (part, label), count in SUBSET.items()}}
    output_temp = Path(str(output_path) + ".tmp")
    metadata_temp = Path(str(metadata_path) + ".tmp")
    try:
        subset.to_csv(output_temp, index=False)
        pd.read_csv(output_temp)  # Confirm that pandas can parse the exported CSV.
        metadata_temp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        os.replace(metadata_temp, metadata_path)
        os.replace(output_temp, output_path)
    finally:
        output_temp.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
    return subset


def main() -> None:
    parser = argparse.ArgumentParser(description="Ambil subset MAGE 5000 dari CSV 10000")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = build_subset(SOURCE, OUTPUT, args.seed)
    print(f"Subset tersimpan: {OUTPUT} ({len(result)} teks)")
    print(result.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
