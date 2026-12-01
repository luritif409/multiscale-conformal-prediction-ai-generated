"""Ekspor Log-Rank dan Likelihood dari checkpoint tanpa memuat model.

Jalankan di folder proyek: python ekspor-skor-lm.py --samples 5000
Checkpoint asli tetap utuh supaya penskoran Binoculars dapat dilanjutkan nanti.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from mcpstudy.scoring import _validate_checkpoint


PROJECT = Path(__file__).resolve().parent


def export_lm(samples: int, project: Path = PROJECT) -> Path:
    source = project / f"teks_MAGE_asli_{samples}.csv"
    checkpoint = project / f"skor_MAGE_asli_{samples}.csv.checkpoint.json"
    output = project / f"skor_MAGE_LM_{samples}.csv"
    metadata_path = Path(str(output) + ".metadata.json")
    for path in (source, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"File tidak ditemukan: {path}")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"Output sudah ada: {output} atau {metadata_path}. Simpan hasil lama sebelum mengulang.")

    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    signature = state["signature"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if signature.get("input_sha256") != digest:
        raise ValueError("CSV sumber tidak cocok dengan checkpoint. Jangan ekspor skor dari input lain.")
    if not {"logrank", "likelihood"} <= set(signature.get("detectors", [])):
        raise ValueError("Checkpoint tidak memuat kedua skor LM.")
    frame = pd.read_csv(source)
    if len(frame) != samples:
        raise ValueError(f"Input harus memiliki {samples} baris, ditemukan {len(frame)}.")
    _validate_checkpoint(state, signature, samples)
    lm = state["lm"]
    if len(lm["length"]) != samples:
        raise ValueError(f"LM belum selesai: {len(lm['length'])}/{samples}. Lanjutkan scoring dahulu.")
    for detector in ("logrank", "likelihood"):
        frame[f"score_{detector}"] = lm[detector]
        frame[f"length_{detector}"] = lm["length"]

    metadata = {
        "detectors": ["logrank", "likelihood"],
        "lm_model": signature["lm_model"],
        "max_tokens": signature["max_tokens"],
        "device_for_lm": signature["device"],
        "score_convention": "higher means more AI-like",
        "source_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "source_input_sha256": digest,
    }
    temporary = Path(str(output) + ".tmp")
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, output)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Ekspor skor Log-Rank dan Likelihood dari checkpoint MAGE")
    parser.add_argument("--samples", type=int, choices=(5000, 10000), default=5000)
    args = parser.parse_args()
    path = export_lm(args.samples)
    print(f"Skor LM tersimpan: {path}")
    print("Checkpoint asli tetap tersedia untuk Binoculars.")


if __name__ == "__main__":
    main()
