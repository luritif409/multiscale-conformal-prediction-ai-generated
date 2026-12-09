"""Write the execution record from the same summaries used in the manuscripts."""
from pathlib import Path
import csv
import json

OUT = Path(__file__).resolve().parent


def read_csv(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def choose(rows, a):
    candidates = [r for r in rows if float(r["alpha"]) == a and r["meets_empirical_target"] == "True"]
    return max(candidates, key=lambda r: (float(r["tpr"]), -float(r["fpr"]))) if candidates else None


def pct(value, sign=False):
    return (f"{100*float(value):+.2f}%" if sign else f"{100*float(value):.2f}%").replace(".", ",")


def pp(value):
    return f"{float(value):+.2f}".replace(".", ",")


def write():
    tag = "holdout" if (OUT / "evaluation_holdout.csv").exists() else "cache"
    rows = read_csv(f"evaluation_{tag}")
    audits = json.loads((OUT / "source_audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    specs = {
        "full/fixed75": "F75", "full/fixed100": "F100", "full/fixed150": "F150",
        "full/quantile6": "Q6", "adaptive/fixed100": "P+F100", "adaptive/quantile6": "P+Q6",
    }
    name = lambda r: specs[f"{r['scoring']}/{r['grouping']}"]
    lines = [
        "Ringkasan eksekusi studi MCP",
        "",
        "Proyek dan sumber",
        "PowerShell dijalankan dari akar repositori mcp_equal_frequency. Analisis memakai Python 3.11 di .venv311, pandas 3.1.1, NumPy 2.4.6, Transformers 4.57.6 dan Matplotlib 3.11.2.",
        "Paper acuan Zhu dkk. (ACL 2025), DOI 10.18653/v1/2025.acl-long.601.",
        "Korpus MAGE Li dkk. (ACL 2024), DOI 10.18653/v1/2024.acl-long.3.",
        "Hash yang dicatat pada protocol.json cocok untuk CSV skor dan CSV induk. Metadata skor juga cocok dengan hash input mentah 5.000 dan checkpoint LM.",
        f"Audit memadankan teks dan label seluruh {audits['matched_text_and_label']:,} ID dengan snapshot lokal MAGE "
        f"{audits['snapshot']}. Versi ini dapat mereproduksi isi lokal yang diperiksa. Nama revisi historis belum dicatat pada metadata eksperimen awal.",
        "ID holdout asli tidak tumpang tindih dengan subset lama, dan tidak ada teks persis berulang pada data induk setelah trim.",
        "Laporan Tahap 2 dan hasil_MAGE_LM_5000 menunjukkan perbandingan panjang telah dilakukan di split lama. Hasil lama diperlakukan sebagai eksplorasi.",
        "Riwayat Git memperlihatkan bahwa hasil_penelitian dan teks_MAGE_10000.csv lama memakai data sintetis. Angka tersebut dikeluarkan dari evaluasi MAGE.",
        "",
        "Jalur eksekusi dan pemetaan kode",
        "siapkan-mage.py dan buat-subset-mage-5000.py mengambil teks MAGE, menetapkan label lokal, lalu mempertahankan ID dan split.",
        "mcpstudy/cli.py score memanggil scoring.score_csv dan score_lm. GPT-2 XL memakai tokenizer tanpa token khusus dengan truncation kanan 512 token.",
        "Likelihood ialah rerata log-probabilitas next token. Log-rank ialah negatif rerata log(1 + jumlah logit di atas logit target). Skor besar lebih mirip AI.",
        "mcpstudy/cli.py run memanggil pipeline.run. data.read_scored_csv dan split_data memeriksa input serta pemisahan. calibration.fixed_bins membuat interval.",
        "calibration.balanced_bins mencocokkan hitungan kumulatif desain ke target kuantil; panjang yang sama tetap satu kelompok.",
        "calibration.thresholds_by_bin mengalibrasi manusia saja. calibration.predict memilih ambang kelompok dan menandai skor yang lebih tinggi.",
        "live.py memakai ambang yang diekspor tanpa kalibrasi ulang untuk teks baru. Alur antarmuka tersebut tidak dipakai untuk menghasilkan metrik.",
        "Kode eksperimen ditambahkan secara terisolasi di MCP_Studi. Ia menggunakan kembali implementasi pengelompokan, kalibrasi, keputusan, dan metrik proyek.",
        "",
        "Konfigurasi dan perintah",
        f"Model GPT-2 XL snapshot {protocol['revision']}. Seed 42. Desain 500 manusia, kalibrasi 2.000 manusia, tiap kohort uji 1.250 manusia dan 1.250 AI.",
        "Target α 0,01 dan 0,005. F100/full merupakan baseline. F75 dan F150 hanya mengubah pengelompokan. Q6 mempertahankan jumlah kelompok setara F100.",
        "L = panjang tokenizer setelah batas 512. Scoring penuh m = L. Prefiks P memakai m = min(L, ceil(sqrt(128 × L))). Target efektif = m − 1.",
        "Aturan m sama antarsplit. Forward kausal bersama memberi komponen per posisi untuk kedua agregasi dan membuat uji berpasangan.",
        "Nilai minimum sampel untuk ambang finite masing-masing 99 dan 199. Kelompok kurang sampel tetap tercatat dengan ambang inf; keputusan positifnya nol.",
        "Min. n kalibrasi F75/F100/F150/Q6 = 70/87/187/311. Kelompok inf pada α 1% = 1/1/0/0; pada α 0,5% = 2/2/1/0.",
        "",
        r'.\.venv311\Scripts\python.exe .\skor-mage.py --samples 5000 --check-only',
        r'.\.venv311\Scripts\python.exe .\skor-mage.py --check-only',
        r'.\.venv311\Scripts\python.exe -m mcpstudy.cli demo --output MCP_Studi/smoke/input.csv --n-human 100 --n-ai 40',
        r'.\.venv311\Scripts\python.exe -m mcpstudy.cli run --input MCP_Studi/smoke/input.csv --output-dir MCP_Studi/smoke/cli --detectors logrank,likelihood --seeds 42 --n-design 20 --n-cal 50 --n-test-human 30 --n-test-ai 30 --no-charts',
        r'.\.venv311\Scripts\python.exe -m unittest discover -s tests -v',
        r'foreach ($w in 75,100,150) { .\.venv311\Scripts\python.exe -m mcpstudy.cli run --input skor_MAGE_LM_5000.csv --output-dir "MCP_Studi/legacy_cli/width_$w" --detectors logrank,likelihood --alphas 0.01,0.005 --seeds 42 --width $w --max-tokens 512 --n-design 500 --n-cal 2000 --n-test-human 1250 --n-test-ai 1250 --no-charts }',
        r'.\.venv311\Scripts\python.exe -m MCP_Studi.study legacy',
        r'.\.venv311\Scripts\python.exe -m MCP_Studi.check_results source',
        "",
        "Skor cache hanya menyimpan agregat per dokumen. Analisis eksplorasi memakai cache identik. Perubahan anggaran token memerlukan keluaran model baru.",
    ]
    lines.append(r".\.venv311\Scripts\python.exe -m MCP_Studi.study score --device cpu --dtype bfloat16 --batch-size 8 --smoke")
    native_log = OUT / "native_scoring_smoke.log"
    if native_log.exists() and "Model scores written" in native_log.read_text(encoding="utf-8", errors="ignore"):
        lines.extend([
            "Scorer CLI bawaan juga diuji dengan empat teks desain terpendek. Tokenisasi dan kedua skor sesuai dengan cache historis pada toleransi pilot.",
            r".\.venv311\Scripts\python.exe -m mcpstudy.cli score --input MCP_Studi/smoke/native_input.csv --output MCP_Studi/smoke/native_scores.csv --detectors logrank,likelihood --lm-model gpt2-xl --device cpu --max-tokens 512",
        ])
    if tag == "holdout":
        settings = json.loads((OUT / "scores_holdout.json").read_text(encoding="utf-8"))
        runtime, device, dtype, bs = settings["torch"], settings["device"], settings["dtype"], settings["batch_size"]
        flags = f"--device {device} --dtype {dtype} --batch-size {bs}"
        lines.extend([
            f"Runtime holdout PyTorch {runtime}, perangkat {device}, presisi {dtype}, batch {bs}. "
            "Dua agregat diturunkan dari satu proses inferensi yang sama pada setiap dokumen.",
            "Ambang dibekukan dan SHA-256 kalibrasi, ambang serta protokol disimpan sebelum scoring holdout.",
            r"$env:HF_HUB_OFFLINE='1'",
            r"$env:PYTHONPATH=$env:TEMP + '/mcp_cuda_torch_ranged'",
            rf".\.venv311\Scripts\python.exe -m MCP_Studi.study score {flags} --smoke",
            rf".\.venv311\Scripts\python.exe -m MCP_Studi.study score --cohort design_cal {flags}",
            r".\.venv311\Scripts\python.exe -m MCP_Studi.study freeze",
            rf".\.venv311\Scripts\python.exe -m MCP_Studi.study score --cohort holdout {flags}",
            r".\.venv311\Scripts\python.exe -m MCP_Studi.study evaluate --cohort holdout",
            r".\.venv311\Scripts\python.exe -m MCP_Studi.check_results",
        ])
    lines.extend(["", f"Hasil utama dari evaluation_{tag}.csv", "Persentase FPR/TPR dibandingkan per predictor dan α. Δ dalam poin persentase terhadap F100."])
    for a in (.01, .005):
        lines.append(f"Target {pct(a)}")
        for r in sorted((r for r in rows if float(r["alpha"]) == a), key=lambda r: (r["predictor"], list(specs.values()).index(name(r)))):
            lines.append(f"  {r['predictor']:10} {name(r):7} FPR {pct(r['fpr']):>6} | TPR {pct(r['tpr']):>7} | "
                         f"F1 {pct(r['f1']):>7} | ΔFPR {pp(r['delta_fpr_pp']):>6} | ΔTPR {pp(r['delta_tpr_pp']):>6} | "
                         f"TP {r['tp']}, FP {r['fp']}, TN {r['tn']}, FN {r['fn']}")
        best = choose(rows, a)
        lines.append(f"  TPR tertinggi yang memenuhi target empiris: {best['predictor']} {name(best)}, "
                     f"TPR {pct(best['tpr'])}, FPR {pct(best['fpr'])}." if best else "  Seluruh FPR empiris melampaui target.")
    lines.extend([
        "",
        "Status dan batas interpretasi",
        "Uji CLI sintetis dan lima tes unit/integrasi lulus. CSV 5.000 dan 10.000 lulus check-only. Ringkasan F100 dan Q6 dari cache cocok dengan arsip lama.",
        "Pilot GPT-2 XL di CPU memakai bfloat16 pada 12 teks. Ini memeriksa eksekusi dan anggaran; metrik deteksi berasal dari evaluasi kohort.",
        "Peluncur sandbox Windows gagal membuat lingkungan proses. Perintah dijalankan lewat runner lokal yang memerlukan eskalasi.",
        "Unduhan awal PyTorch CUDA sempat tertahan. Rangkaian scoring memakai wheel resmi dari unduhan rentang yang diverifikasi dengan SHA-256 dan dipasang di direktori sementara.",
        "Percobaan instalasi dependensi DirectML mengalami timeout dan fallback itu tidak dipakai pada hasil.",
        f"Jarak variasi total komposisi kategori sumber manusia antara calibration dan holdout adalah "
        f"{audits['human_source_total_variation_calibration_vs_holdout']:.4f}. Perbedaan ini membatasi asumsi pertukaran data manusia.",
        "Angka menggambarkan satu seed, satu holdout lokal dan satu model dasar. ID prompt, hubungan sumber per pasangan dan hampir-duplikat belum diverifikasi.",
        "RealDet dan Binoculars berada di luar pembandingan ini. Waktu inferensi prefiks tersendiri belum diukur karena forward penuh dipakai bersama.",
        "",
        "Lokasi keluaran",
        "Draft_Manuskrip_MCP.docx dan Manuskrip_MCP_Template_Jurnal.docx berada di MCP_Studi.",
        f"evaluation_{tag}.csv, sample_results_{tag}.csv, dan metrics_by_bin_{tag}.csv memuat hasil utama.",
        "evaluation_cache.csv dan sample_results_cache.csv memuat perbandingan eksplorasi. legacy_cli/ memuat keluaran CLI untuk lebar 75, 100, dan 150.",
        "split_membership.csv memetakan ID dan peran. source_audit.json dan source_composition.csv mencatat bukti audit data.",
        "sample_results memakai label 0 untuk manusia dan 1 untuk AI. Kolom prediction berisi keputusan uji; baris desain/kalibrasi menyimpan skor, kelompok dan ambang tanpa keputusan uji.",
        "smoke.log, legacy_cli.log, cache.log, holdout_run.log, dan verification.log mencatat eksekusi dan verifikasi.",
        "",
        "Format jurnal",
        "Versi Inggris memakai template Word JSCI yang diberikan, termasuk halaman pembuka satu kolom, isi dua kolom, penomoran bagian Romawi, tabel asli Word, persamaan OMML serta referensi IEEE.",
        "Panduan penulis yang dapat dibaca di https://secureailabs.org/for-authors.html meminta format satu kolom spasi ganda untuk pengajuan awal dan memberi rentang abstrak 200–250 kata. Naskah mengikuti tata letak template lampiran sesuai permintaan, dan memenuhi batas kata yang lebih ketat serta empat Index Terms alfabetis.",
        "Tautan panduan spesifik templat di secureailabs.org/v2/jsci-guidelines.html mengarah ke laman utama saat diperiksa. Nama penulis, afiliasi, kontak, kontribusi, pendanaan, konflik kepentingan dan konfirmasi etik tetap berupa isian.",
        "",
        "Verifikasi dokumen",
        "Draf lama menyumbang hipotesis dan konteks metode. Alur studi baru ditampilkan sebagai pseudocode yang dapat diedit. Kedua DOCX dibuka dengan Microsoft Word dan dirender ke PDF untuk pemeriksaan halaman. Tabel, persamaan, teks, dan daftar pustaka dapat diedit di Word.",
        "Metrik diverifikasi ulang dari prediksi per sampel. Grafik dibuat dari CSV evaluasi yang juga mengisi tabel Word.",
    ])
    if tag == "holdout":
        idx = lines.index("Lokasi keluaran") + 3
        lines.insert(idx, "scores_design_cal.csv, scores_holdout.csv dan thresholds_frozen.csv menyimpan hasil scoring dan ambang yang dibekukan.")
    else:
        lines.append("Evaluasi holdout dan ablasi prefiks lengkap masih diperlukan. Hasil angka di sini hanya berasal dari subset arsip.")
    (OUT / "Ringkasan_Eksekusi.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write()

