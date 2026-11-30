# Studi MCP dengan kelompok panjang seimbang

Proyek Python untuk membandingkan **MCP berlebar tetap** (baseline paper) dan
**MCP dengan kelompok panjang berdasarkan frekuensi seimbang**. Tiga detektor
yang didukung: Binoculars, Log-Rank, dan Likelihood. Kedua metode memakai skor
yang identik untuk setiap detektor. Bobot detektor tidak dilatih ulang.

Paper acuan: Zhu dkk. (2025), *Reliably Bounding False Positives: A Zero-Shot
Machine-Generated Text Detection Framework via Multiscaled Conformal Prediction*,
[ACL Anthology](https://aclanthology.org/2025.acl-long.601/).

## Instalasi

Gunakan Python 3.10 atau yang lebih baru. Jalur evaluasi **skor yang telah
dihitung** cukup memakai dependensi ringan:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Untuk menghitung skor dengan model bahasa, tambahkan:

```bash
pip install -r requirements-models.txt
pip install git+https://github.com/ahans30/Binoculars.git
```

Perintah terakhir menginstal implementasi Binoculars milik penulis aslinya.
Model bahasa diunduh oleh library model pada eksekusi pertama. Dua model Falcon
7B bawaan Binoculars membutuhkan sumber daya besar. Jika perangkat lokal tidak
memadai, hitung skor di lingkungan yang memadai dan jalankan tahap `run` dari
CSV skor. Penggunaan model lain atau tokenisasi lain mengubah protokol dan
harus ditulis dalam laporan.

## Data input

Program **tidak menyertakan dataset penelitian** dan tidak mengunduh RealDet
secara otomatis. Siapkan CSV teks dengan kolom:

```csv
id,text,label
1,"Contoh teks pertama",human
2,"Contoh teks kedua",ai
```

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

## Jalankan seluruh tahap

Contoh uji alur memakai data **sintetis** (angka ini bukan hasil penelitian):

```bash
python -m mcpstudy.cli demo --output contoh_sintetis.csv
python -m mcpstudy.cli run --input contoh_sintetis.csv --output-dir hasil_demo
```

Data penelitian dengan skor dari model yang sudah tersedia:

```bash
python -m mcpstudy.cli run --input skor_penelitian.csv --output-dir hasil_penelitian \
  --detectors binoculars,logrank,likelihood \
  --alphas 0.01,0.005 --seeds 42,43,44,45,46 \
  --width 100 --max-tokens 512 \
  --n-design 1000 --n-cal 4000 --n-test-human 2500 --n-test-ai 2500
```

Untuk menghitung skor dari model, jika sumber daya mencukupi:

```bash
python -m mcpstudy.cli score --input teks_penelitian.csv \
  --output skor_penelitian.csv --detectors binoculars,logrank,likelihood \
  --lm-model gpt2-xl --device cuda --max-tokens 512
```

Opsi `--device cpu` tersedia untuk skor Log-Rank dan Likelihood tetapi lambat.
Implementasi resmi Binoculars memilih perangkatnya sendiri. Jika ingin memakai
model lain, lihat `python -m mcpstudy.cli score --help`. Bahasa dan domain data
harus sesuai dengan model yang dipilih. Pembagian data dan skor harus dibekukan
sebelum membaca hasil uji.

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
panjang, kebocoran `group_id` antarpembagian, dan alur dua metode pada tiga
detektor. Uji sintetis memverifikasi program saja; angka paper atau angka
penelitian memerlukan dataset dan bobot model yang sebenarnya.

## Aplikasi Streamlit untuk satu teks baru

`app.py` adalah antarmuka tambahan. File eksperimen, fungsi kuantil, pembagian
data, dan perhitungan skor batch sebelumnya **tidak diubah**. Aplikasi memuat
`bins.csv` dan `thresholds.csv` yang sudah dibekukan, lalu memakai fungsi
`predict` yang sama seperti eksperimen. Masukan pengguna tidak dipakai untuk
kalibrasi ulang.

1. Jalankan eksperimen `run` memakai **skor asli**, bukan `demo` sintetis.
2. Pastikan folder hasil berisi `bins.csv`, `thresholds.csv`, `manifest.json`.
3. Salin metadata yang dihasilkan `score` (bernama
   `skor_penelitian.csv.metadata.json`) menjadi `hasil_penelitian/model_config.json`.
   Bila skor dihitung oleh program lain, buat `model_config.json` menurut
   `model_config.example.json`, dengan **ID model dan batas token yang persis
   sama** seperti ketika menghasilkan skor kalibrasi. Jangan memakai contoh
   default bila model aslinya berbeda.
4. Instal dependensi dan jalankan dari folder proyek:

```bash
pip install -r requirements-streamlit.txt
MCP_RESULTS_DIR=hasil_penelitian streamlit run app.py
```

Di Windows PowerShell, atur `MCP_RESULTS_DIR` dengan sintaks PowerShell atau
isi lokasi folder melalui panel kiri aplikasi. Untuk publikasi, letakkan
`bins.csv`, `thresholds.csv`, `manifest.json`, dan `model_config.json` dalam
folder hasil pada proyek yang dijalankan. Data mentah penelitian tidak perlu
ditampilkan oleh aplikasi.

Saat tombol **Uji teks** ditekan, aplikasi menghitung skor Binoculars,
Log-Rank, dan Likelihood dari teks baru, lalu menampilkan **enam baris**
(tiga detektor × dua metode) untuk **satu target FPR terpilih**. Jika folder
hasil menyediakan dua nilai FPR, pilih satu melalui panel kiri; hasil terakhir
dan riwayat pengujian selama sesi dapat diunduh. Aplikasi menampilkan panjang
token, skor, ambang, keputusan, dan waktu. Riwayat hanya disimpan dalam sesi
Streamlit; tidak otomatis menjadi dataset kalibrasi.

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
