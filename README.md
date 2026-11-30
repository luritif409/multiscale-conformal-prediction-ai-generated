# Studi MCP dengan kelompok panjang seimbang

Proyek Python untuk membandingkan **MCP berlebar tetap** (baseline paper) dan
**MCP dengan kelompok panjang berdasarkan frekuensi seimbang**. Tiga detektor
yang didukung: Binoculars, Log-Rank, dan Likelihood. Kedua metode memakai skor
yang identik untuk setiap detektor. Bobot detektor tidak dilatih ulang.

Paper acuan: Zhu dkk. (2025), *Reliably Bounding False Positives: A Zero-Shot
Machine-Generated Text Detection Framework via Multiscaled Conformal Prediction*,
[ACL Anthology](https://aclanthology.org/2025.acl-long.601/).

## Panduan langkah demi langkah (Windows PowerShell)

Semua perintah di bawah dijalankan dari folder **`mcp_equal_frequency`**.
Pastikan folder itu memuat `siapkan-mage.py`, `buat-subset-mage-5000.py`,
`skor-mage.py`, dan subfolder `mcpstudy`. Jika memakai ZIP proyek, ekstrak ke
folder induknya, lalu masuk ke `mcp_equal_frequency`. File CSV penelitian yang
telah Anda buat tidak disertakan di dalam ZIP.

### Langkah 1 — Siapkan Python dan dependensi

Gunakan Python 3.11 dan virtual environment yang sama untuk semua tahap.
Binoculars memakai dependensi lama yang lebih cocok dengan Python 3.11 daripada
Python 3.13. Jika `.venv311` sudah tersedia dan dependensi sudah terpasang,
lewati pembuatan environment dan pemasangan ulang.

```powershell
py -0p
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install --upgrade pip
.\.venv311\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv311\Scripts\python.exe -m pip install "https://github.com/ahans30/Binoculars/archive/refs/heads/main.zip"
.\.venv311\Scripts\python.exe -c "import pandas, torch, transformers; from binoculars import Binoculars; print('Dependensi siap')"
```

Perintah URL memasang implementasi Binoculars dari penulisnya tanpa memerlukan
Git di Windows. Bila `py -3.11` tidak ditemukan, pasang Python 3.11 dahulu.
Unduhan bobot GPT-2 XL dan kedua model Falcon 7B baru berlangsung ketika tahap
penskoran dimulai. Model Falcon membutuhkan sumber daya besar; `--device cpu`
hanya mengatur model LM untuk Log-Rank dan Likelihood. Binoculars memilih
perangkatnya sendiri. Pemasangan Streamlit untuk antarmuka web bersifat opsional
dan dijelaskan di bagian akhir.

### Langkah 2 — Siapkan dan periksa CSV MAGE 10.000

Jika `teks_MAGE_asli_10000.csv` **belum ada**, buat dengan:

```powershell
.\.venv311\Scripts\python.exe .\siapkan-mage.py
```

Jika CSV **sudah ada**, cukup periksa; jangan jalankan `siapkan-mage.py` lagi
karena skrip itu tidak menimpa file yang ada:

```powershell
.\.venv311\Scripts\python.exe .\skor-mage.py --check-only
```

Hasil yang diharapkan adalah `CSV valid: 10,000 teks`. Bila muncul
`ParserError: Expected 4 fields ... saw ...`, file tersebut rusak. Buat ulang
dengan perintah berikut; file lama akan diberi nama cadangan dan tetap disimpan:

```powershell
.\.venv311\Scripts\python.exe .\skor-mage.py --regenerate-input --check-only
```

Jangan memakai `on_bad_lines='skip'`: itu membuang teks dan mengubah pembagian
eksperimen. Berkas MAGE yang valid berisi `id,text,label,split`.

### Langkah 3 — Tentukan jumlah teks sebelum penskoran

| Pilihan | Design manusia | Calibration manusia | Test manusia | Test AI | Perintah penskoran |
| --- | ---: | ---: | ---: | ---: | --- |
| 10.000 (asal) | 1.000 | 4.000 | 2.500 | 2.500 | `skor-mage.py` |
| 5.000 (subset) | 500 | 2.000 | 1.250 | 1.250 | `skor-mage.py --samples 5000` |

Jika memilih 5.000, buat subset **dari CSV 10.000 yang sudah valid**. Skrip
memilih separuh tiap bagian dengan seed 42, mempertahankan ID asli, dan
menyimpan `teks_MAGE_asli_5000.csv.provenance.json` (seed, ID terpilih, dan
hash SHA-256 sumber). CSV 10.000 tetap utuh.

```powershell
.\.venv311\Scripts\python.exe .\buat-subset-mage-5000.py
.\.venv311\Scripts\python.exe .\skor-mage.py --samples 5000 --check-only
```

Hasil pengecekan yang diharapkan adalah `CSV valid: 5,000 teks`. Jika subset
5.000 sudah ada, langsung jalankan pengecekan tanpa membuatnya lagi. Program
menolak menimpa subset atau hasil skor yang sudah ada.

### Langkah 4 — Hitung skor ketiga detektor

Jalankan **salah satu** perintah sesuai pilihan pada langkah 3:

```powershell
# Untuk 5.000 teks:
.\.venv311\Scripts\python.exe .\skor-mage.py --samples 5000

# Untuk 10.000 teks:
.\.venv311\Scripts\python.exe .\skor-mage.py
```

Nilai bawaan: `--lm-model gpt2-xl`,
`--binoculars-observer tiiuae/falcon-7b`,
`--binoculars-performer tiiuae/falcon-7b-instruct`, `--max-tokens 512`, dan
`--device cpu`. Log-Rank serta Likelihood dihitung dalam **satu proses LM**;
sesudah LM selesai, Binoculars berjalan sebagai tahap tersendiri. Model tidak
dilatih ulang.

Progress bar seperti `LM [#-------] 0.1% 8/10000 ... cp:0` berarti 8 dari
10.000 teks sudah dihitung, tetapi belum ada checkpoint. Angka setelah tanda
`<` ialah perkiraan waktu **sisa tahap saat ini**, bukan sisa seluruh proses;
angkanya masih mudah berubah pada awal run. Untuk 5.000 teks, bar harus
menampilkan `.../5000`. Jika masih `.../10000`, hentikan dengan `Ctrl+C` dan
jalankan perintah `--samples 5000` dari awal.

Contoh perhitungan kasar: jika **100 teks memerlukan 8 menit**, maka satu
tahap 10.000 teks memerlukan sekitar 13 jam 20 menit, sedangkan satu tahap
5.000 teks sekitar 6 jam 40 menit. LM dan Binoculars mempunyai waktu
masing-masing; pemuatan model dan perubahan panjang teks membuat waktu nyata
berbeda dari perkiraan ini.

### Langkah 5 — Checkpoint dan pemulihan

Setiap **100 teks** serta pada teks terakhir, progres LM atau Binoculars
disimpan. `cp:0` pada awal run normal; setelah teks ke-100 menjadi `cp:100`.
Checkpoint dibuat terpisah menurut ukuran data:

| Jumlah teks | File checkpoint | File skor akhir |
| --- | --- | --- |
| 5.000 | `skor_MAGE_asli_5000.csv.checkpoint.json` | `skor_MAGE_asli_5000.csv` |
| 10.000 | `skor_MAGE_asli_10000.csv.checkpoint.json` | `skor_MAGE_asli_10000.csv` |

Jika proses terhenti setelah checkpoint tersimpan, jalankan **perintah pada
langkah 4 yang sama**; program membaca checkpoint dan melanjutkan dari posisi
terakhir. Input CSV dan pengaturan model harus sama. Pekerjaan setelah
checkpoint terakhir (maksimal 99 teks) diulang. Jika berhenti sebelum teks
ke-100, tahap LM dimulai lagi dari awal. Proses lama yang dimulai sebelum fitur
checkpoint terpasang tidak dapat menghasilkan checkpoint secara retroaktif.

CSV skor akhir dan `.metadata.json` baru siap setelah **kedua tahap** selesai.
Setelah berhasil, checkpoint dihapus. Jangan mengubah CSV sumber atau
checkpoint selama penskoran berlangsung.

Jika muncul `TypeError: ProgressBar.update() takes 1 positional argument`,
ganti **kedua** file `skor-mage.py` dan `mcpstudy/scoring.py` dengan versi terbaru
dari paket proyek. Error itu berasal dari versi awal progress bar. Uji yang
menjalankan loop LM tanpa bobot model sekarang mencakup pemanggilan `update(1)`.

### Langkah 6 — Evaluasi MCP setelah CSV skor selesai

Untuk 5.000 teks, gunakan jumlah bagian yang sesuai dan satu seed karena
`split` telah ditentukan sebelumnya:

```powershell
.\.venv311\Scripts\python.exe -m mcpstudy.cli run --input .\skor_MAGE_asli_5000.csv --output-dir .\hasil_MAGE_5000 --detectors binoculars,logrank,likelihood --alphas 0.01,0.005 --seeds 42 --width 100 --max-tokens 512 --n-design 500 --n-cal 2000 --n-test-human 1250 --n-test-ai 1250
```

Untuk 10.000 teks:

```powershell
.\.venv311\Scripts\python.exe -m mcpstudy.cli run --input .\skor_MAGE_asli_10000.csv --output-dir .\hasil_MAGE_10000 --detectors binoculars,logrank,likelihood --alphas 0.01,0.005 --seeds 42 --width 100 --max-tokens 512 --n-design 1000 --n-cal 4000 --n-test-human 2500 --n-test-ai 2500
```

Bandingkan metode berlebar tetap dan berfrekuensi seimbang dari `summary.csv`.
Periksa juga `bins.csv` dan kolom `empty_or_infinite_bins`. Pada target FPR
0,5% (`alpha=0.005`), kelompok dengan kurang dari 199 teks manusia untuk
kalibrasi memiliki ambang `inf` dan tidak memprediksi AI. Hal ini lebih mungkin
terjadi pada subset 5.000; pertimbangkan saat menafsirkan hasil.

## Format CSV dan data lain

Program **tidak menyertakan dataset penelitian** dan tidak mengunduh RealDet
secara otomatis. Siapkan CSV teks dengan kolom:

```csv
id,text,label
1,"Contoh teks pertama",human
2,"Contoh teks kedua",ai
```

Contoh 50 baris tersedia pada `data_dummy_50.csv` (25 label `human` dan
25 label `ai`). Semua teks tersebut dibuat sebagai simulasi untuk memeriksa
format input dan alur program; label `human` di file ini bukan bukti bahwa
teks ditulis oleh manusia. Jangan gunakan file ini untuk melaporkan akurasi
deteksi atau validitas kalibrasi. Selain itu, perintah `run` dengan ukuran
pembagian bawaan memerlukan dataset jauh lebih besar dari 50 baris.

Label dapat berupa `human`/`ai` atau `0`/`1`. Setelah penskoran, formatnya:

```text
id,text,label,
score_binoculars,length_binoculars,
score_logrank,length_logrank,
score_likelihood,length_likelihood
```

Satu baris CSV tetap memuat semua kolom tersebut; baris di atas hanya dipisah
agar mudah dibaca. Skor **lebih tinggi harus berarti lebih mirip teks AI**:
program `score` membalik tanda skor mentah Binoculars; untuk Log-Rank digunakan
negatif rerata log-peringkat; untuk Likelihood digunakan rerata log-probabilitas.
Jika memakai skor dari luar, lakukan orientasi yang sama sebelum `run`.
Program `score` menulis metadata model di samping CSV; `run` menyimpan hash
SHA-256 CSV masukan di `manifest.json`.

Teks yang identik dan ID duplikat ditolak. Jika teks manusia dan teks AI
berasal dari prompt/sumber yang sama, tambahkan `group_id` **dan pembagian
`split` yang ditentukan di muka** supaya pasangan tidak tersebar ke bagian
data berbeda. Nilai `split` adalah `design`, `calibration`, `test`. Bagian
`design` dan `calibration` hanya berisi manusia. Bila `split` sudah disediakan,
gunakan `--seeds 42` saja; untuk lima seed, buat lima pembagian data yang
benar-benar berbeda. Tanpa `split`, pembagian acak dilakukan per baris;
gunakan hanya jika tidak ada relasi prompt/sumber antarteks.

## Contoh penggunaan untuk CSV lain

Contoh uji alur memakai data **sintetis** (angka ini bukan hasil penelitian):

```bash
python -m mcpstudy.cli demo --output contoh_sintetis.csv
python -m mcpstudy.cli run --input contoh_sintetis.csv --output-dir hasil_demo
```

Jika CSV lain **tidak memiliki pembagian `split` tetap**, contoh parameter di
bawah dapat membuat pembagian acak untuk beberapa seed. Jangan gunakan lima
seed untuk CSV MAGE di langkah 6 karena split MAGE sudah ditentukan.

```bash
python -m mcpstudy.cli run --input skor_penelitian.csv --output-dir hasil_penelitian \
  --detectors binoculars,logrank,likelihood \
  --alphas 0.01,0.005 --seeds 42,43,44,45,46 \
  --width 100 --max-tokens 512 \
  --n-design 1000 --n-cal 4000 --n-test-human 2500 --n-test-ai 2500
```

Untuk menghitung skor CSV lain dengan model, jika sumber daya mencukupi:

```bash
python -m mcpstudy.cli score --input teks_penelitian.csv \
  --output skor_penelitian.csv --detectors binoculars,logrank,likelihood \
  --lm-model gpt2-xl --device cuda --max-tokens 512
```

Opsi `--device cpu` tersedia untuk skor Log-Rank dan Likelihood tetapi lambat.
Implementasi resmi Binoculars memilih perangkatnya sendiri. Jika ingin memakai
model lain, lihat `python -m mcpstudy.cli score --help`. Bahasa dan domain data
harus sesuai dengan model yang dipilih. Pembagian data dan skor harus dibekukan
sebelum membaca hasil uji. Perintah `score` ini juga membuat checkpoint di
`<output>.checkpoint.json` dan dapat dilanjutkan dengan argumen yang sama.

## Tahap yang disimpan

| Tahap | Artefak |
| --- | --- |
| Konfigurasi | `manifest.json`, `plots/01_skenario.png` |
| Persiapan data | `split_seed_*.csv`, `plots/02_pembagian_data.png` |
| Tokenisasi | kolom `length_*`, `plots/03_panjang_*.png` |
| Skor detektor | kolom `score_*`, `plots/04_skor_*.png` |
| Kelompok tetap | `bins.csv`, `plots/05_jumlah_kelompok_*.png` |
| Kelompok seimbang | `bins.csv`, `plots/06_lebar_kelompok_*.png` |
| Kalibrasi | `thresholds.csv`, `plots/07_ambang_*.png` |
| Prediksi | `predictions.csv`, `plots/08_prediksi_*.png`, `plots/08_kebingungan_*.png`, `plots/08_skor_uji_*.png` |
| Evaluasi | `summary.csv`, `metrics_by_bin.csv`, `plots/09_*.png` |
| Pengulangan | `plots/10_variasi_seed_*.png` |

Kelompok seimbang dirancang dari panjang teks **design**, bukan skor kalibrasi.
Kedua metode kemudian menghitung kuantil dari teks manusia **calibration**.
Rumus indeks kuantil: `ceil((n + 1) * (1 - alpha))`. Bila indeks lebih besar
daripada jumlah sampel di suatu kelompok, ambang menjadi `inf` dan kelompok
tersebut tidak mengeluarkan prediksi AI. Jumlah kelompok demikian dicatat pada
`summary.csv`. Prediksi memakai aturan **skor > ambang**.

Jumlah kelompok usulan sama dengan jumlah interval tetap yang ditentukan oleh
`max_tokens` dan `width`; batas kelompok usulan dihitung dari kuantil panjang
teks `design`. Panjang token yang sama tidak dipisah. Maka jumlah sampel pada
kalibrasi hanya *mendekati* seimbang, bukan pasti sama. Bila target utama ingin
meniru pengaturan panjang lain dalam paper, ubah `--max-tokens` dengan cara yang
sama pada ketiga detektor dan siapkan skor yang dihitung dengan batas itu.

## Pengujian kode

```bash
python -m unittest discover -s tests -v
```

Uji lokal menutup aturan kuantil ketika kelompok kecil, konsistensi batas
panjang, kebocoran `group_id` antarpembagian, alur dua metode pada tiga
detektor, pembuatan subset 5.000, pemulihan checkpoint, dan progress bar LM.
Uji sintetis memverifikasi program saja; angka paper atau angka penelitian
memerlukan dataset dan bobot model yang sebenarnya.

## Aplikasi Streamlit untuk satu teks baru

`app.py` adalah antarmuka tambahan. Aplikasi memuat
`bins.csv` dan `thresholds.csv` yang sudah dibekukan, lalu memakai fungsi
`predict` yang sama seperti eksperimen. Masukan pengguna tidak dipakai untuk
kalibrasi ulang.

1. Jalankan eksperimen `run` memakai **skor asli**, bukan `demo` sintetis.
2. Pastikan folder hasil berisi `bins.csv`, `thresholds.csv`, `manifest.json`.
3. Aplikasi mencoba membaca metadata yang dihasilkan `score` (bernama
   `skor_penelitian.csv.metadata.json`) melalui lokasi CSV skor di
   `manifest.json`. Jika CSV atau metadatanya sudah dipindah, salin metadata
   tersebut menjadi `hasil_penelitian/model_config.json`.
   Bila skor dihitung oleh program lain, buat `model_config.json` menurut
   `model_config.example.json`, dengan **ID model dan batas token yang persis
   sama** seperti ketika menghasilkan skor kalibrasi. Jangan memakai contoh
   default bila model aslinya berbeda.
4. Instal dependensi dan jalankan dari folder proyek:

```bash
pip install -r requirements-streamlit.txt
MCP_RESULTS_DIR=hasil_penelitian streamlit run app.py
```

Di Windows PowerShell, Anda dapat memilih hasil 5.000 secara langsung:

```powershell
$env:MCP_RESULTS_DIR = ".\hasil_MAGE_5000"
.\.venv311\Scripts\python.exe -m streamlit run app.py
```

Anda juga dapat memilih lokasi folder melalui panel kiri aplikasi. Aplikasi otomatis memilih
`hasil_penelitian`, `hasil_MAGE`, `results`, atau `hasil_demo` jika folder
tersebut sudah memiliki `thresholds.csv`. Jika hasil disimpan di folder lain,
pilih nama foldernya di panel kiri. Saat tombol ditekan sebelum berkas siap,
aplikasi menampilkan penyebab spesifik alih-alih diam. Untuk publikasi, letakkan
`bins.csv`, `thresholds.csv`, `manifest.json`, dan `model_config.json` dalam
folder hasil pada proyek yang dijalankan. Data mentah penelitian tidak perlu
ditampilkan oleh aplikasi.

Dengan virtual environment Windows yang dibuat di atas, jalankan:

```powershell
.\.venv311\Scripts\python.exe -m streamlit run app.py
```

Saat tombol **Uji teks** ditekan, aplikasi menghitung skor Binoculars,
Log-Rank, dan Likelihood dari teks baru. Hasilnya muncul tepat di bawah input
sebagai **dua tabel**, masing-masing tiga detektor: baseline berlebar tetap dan
usulan berfrekuensi seimbang. Tabel lengkap **enam skenario** dan riwayat sesi
dapat dibuka di bawahnya untuk satu target FPR terpilih. Jika folder hasil
menyediakan dua nilai FPR, pilih satu melalui panel kiri. Tabel menampilkan
panjang token, skor, ambang, keputusan, serta waktu dalam detail lengkap.
Riwayat dapat diunduh sebagai CSV dan hanya disimpan selama sesi Streamlit;
masukan baru tidak otomatis menjadi data kalibrasi. Kotak teks tetap terlihat
saat folder hasil belum siap, disertai daftar file yang perlu dilengkapi.

Model untuk Log-Rank dan Likelihood dimuat sekali dan digunakan bersama.
Implementasi resmi Binoculars juga dimuat sekali. Model Binoculars bawaan
berukuran besar; jalankan pada komputer/server yang memadai. Bila model,
dependensi, atau artefak kalibrasi belum tersedia, aplikasi menampilkan
kesalahan alih-alih membuat skor atau prediksi palsu. Aplikasi ini menampilkan
**prediksi teks baru**; FPR, TPR, dan F1 tetap berasal dari data uji berlabel
di `summary.csv`, bukan dari satu masukan teks.

## Penafsiran

Bandingkan FPR dan TPR pada setiap detektor dengan pembagian data identik.
Target FPR adalah jaminan *marginal probabilistik* dengan asumsi teks manusia
kalibrasi dan uji sepadan; FPR empiris satu kumpulan uji bisa melebihi target.
Jangan memakai hasil detektor sebagai bukti tunggal asal tulisan seseorang.
