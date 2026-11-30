"""Validate a MAGE CSV and score it with the three project detectors.

Run from any directory with the project's Python environment:
    python skor-mage.py --check-only
    python skor-mage.py --regenerate-input

Regeneration keeps a damaged input as a timestamped backup. Detector models
are loaded only after input validation succeeds.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
from pathlib import Path
from uuid import uuid4

import pandas as pd


PROJECT = Path(__file__).resolve().parent
INPUT = PROJECT / "teks_MAGE_asli_5000.csv"
OUTPUT = PROJECT / "skor_MAGE_asli_5000.csv"
EXPECTED_BY_SIZE = {
    10000: {("design", "human"): 1000,
            ("calibration", "human"): 4000,
            ("test", "human"): 2500,
            ("test", "ai"): 2500},
    5000: {("design", "human"): 500,
           ("calibration", "human"): 2000,
           ("test", "human"): 1250,
           ("test", "ai"): 1250},
}


def validate(path: Path, samples: int = 10000) -> None:
    if not path.is_file():
        raise ValueError(f"File input tidak ditemukan: {path}")
    try:
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f"CSV tidak dapat dibaca: {exc}") from exc

    expected_columns = ["id", "text", "label", "split"]
    if list(frame.columns) != expected_columns:
        raise ValueError(
            f"Kolom harus {expected_columns}, ditemukan {list(frame.columns)}"
        )
    if frame.isna().any().any() or frame["text"].astype(str).str.strip().eq("").any():
        raise ValueError("CSV berisi nilai kosong pada kolom wajib")
    if frame["id"].duplicated().any() or frame["text"].duplicated().any():
        raise ValueError("CSV berisi ID atau teks duplikat")
    counts = frame.groupby(["split", "label"]).size().to_dict()
    expected = EXPECTED_BY_SIZE[samples]
    if counts != expected:
        raise ValueError(f"Jumlah/split/label tidak sesuai: {counts}; diharapkan {expected}")
    print(f"CSV valid: {len(frame):,} teks, empat kolom, pembagian sesuai.")


def regenerate(path: Path) -> None:
    prepare_path = PROJECT / "siapkan-mage.py"
    if not prepare_path.is_file():
        raise FileNotFoundError(f"Skrip persiapan MAGE tidak ditemukan: {prepare_path}")
    spec = importlib.util.spec_from_file_location("siapkan_mage", prepare_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Skrip persiapan MAGE tidak dapat dimuat: {prepare_path}")
    siapkan_mage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(siapkan_mage)

    suffix = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    temporary = path.with_name(f".{path.stem}_{suffix}.csv")
    siapkan_mage.OUTPUT = temporary
    try:
        siapkan_mage.main()
        validate(temporary)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    if path.exists():
        backup = path.with_name(f"{path.stem}_cadangan_{suffix}.csv")
        path.replace(backup)
        print(f"File lama disimpan: {backup}")
    temporary.replace(path)
    print(f"Input baru siap: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validasi MAGE dan hitung tiga skor detektor")
    parser.add_argument("--samples", type=int, choices=(5000, 10000), default=10000,
                        help="Jumlah teks; default 10000, untuk subset gunakan 5000")
    parser.add_argument("--regenerate-input", action="store_true",
                        help="Buat ulang input yang hilang/rusak; simpan file lama sebagai cadangan")
    parser.add_argument("--check-only", action="store_true",
                        help="Periksa CSV tanpa mengunduh atau menjalankan model")
    parser.add_argument("--lm-model", default="gpt2-xl")
    parser.add_argument("--binoculars-observer", default="tiiuae/falcon-7b")
    parser.add_argument("--binoculars-performer", default="tiiuae/falcon-7b-instruct")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--device", default="cpu", help="Perangkat untuk GPT-2 XL saja")
    parser.add_argument("--bfloat16", action="store_true")
    args = parser.parse_args()
    input_path = PROJECT / f"teks_MAGE_asli_{args.samples}.csv"
    output_path = PROJECT / f"skor_MAGE_asli_{args.samples}.csv"

    try:
        validate(input_path, args.samples)
    except ValueError as exc:
        if args.samples == 5000:
            parser.error(f"{exc}\nBuat subset dengan: python buat-subset-mage-5000.py")
        if not args.regenerate_input:
            parser.error(f"{exc}\nGunakan --regenerate-input untuk membuat ulang MAGE tanpa menghapus file lama.")
        print(f"Input perlu dibuat ulang: {exc}")
        regenerate(input_path)

    if args.check_only:
        return
    if output_path.exists():
        parser.error(f"Output sudah ada: {output_path}. Pindahkan/beri nama lain sebelum mengulang.")
    if args.max_tokens < 2:
        parser.error("--max-tokens minimal 2")

    try:
        from binoculars import Binoculars  # noqa: F401  (check before scoring)
    except ImportError as exc:
        parser.error(
            f"Binoculars belum dapat diimpor: {exc}. Pasang di environment yang sama "
            "sesuai petunjuk README.md."
        )

    from mcpstudy import scoring
    if not hasattr(scoring, "ProgressBar"):
        parser.error("Paket mcpstudy masih versi lama. Perbarui seluruh folder proyek "
                     "agar progress bar dan checkpoint tersedia.")

    print("Menghitung Log-Rank dan Likelihood, kemudian Binoculars...")
    scoring.score_csv(
        str(input_path), str(output_path), ("binoculars", "logrank", "likelihood"),
        args.lm_model, args.binoculars_observer, args.binoculars_performer,
        args.max_tokens, args.device, args.bfloat16,
        checkpoint_path=str(output_path) + ".checkpoint.json",
    )
    print(f"Skor tersimpan: {output_path}")


if __name__ == "__main__":
    main()
