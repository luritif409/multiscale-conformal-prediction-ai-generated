"""Streamlit live inference for the six calibrated experiment scenarios.

Run: streamlit run app.py
No calibration or model weights are updated by this UI.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from mcpstudy.live import available_settings, decisions, load_bundle
from mcpstudy.live_scoring import LiveBinoculars, LiveLM


@st.cache_resource(show_spinner="Memuat model Log-Rank dan Likelihood...")
def get_lm(model_id: str, device: str) -> LiveLM:
    return LiveLM(model_id, device)


@st.cache_resource(show_spinner="Memuat model Binoculars...")
def get_binoculars(observer: str, performer: str, max_tokens: int,
                   bfloat16: bool) -> LiveBinoculars:
    return LiveBinoculars(observer, performer, max_tokens, bfloat16)


st.set_page_config(page_title="Uji Teks MCP", page_icon="📄", layout="wide")
st.title("Uji Teks Buatan AI dengan MCP")
st.caption("Tiga detektor × dua metode kalibrasi. Ambang berasal dari eksperimen yang telah selesai.")

with st.sidebar:
    st.header("Pengaturan")
    folder = Path(st.text_input("Folder hasil kalibrasi", os.environ.get("MCP_RESULTS_DIR", "results")))

required = ["bins.csv", "thresholds.csv", "manifest.json", "model_config.json"]
missing = [name for name in required if not (folder / name).is_file()]
if missing:
    st.info("Siapkan hasil eksperimen dan konfigurasi model di folder hasil: "
            + ", ".join(missing) + ". Ikuti petunjuk Streamlit pada README.md.")
    st.stop()

try:
    config = json.loads((folder / "model_config.json").read_text(encoding="utf-8"))
    seeds, alphas = available_settings(folder)
    if not seeds or not alphas:
        raise ValueError("Belum ada seed atau target FPR dalam hasil kalibrasi")
    with st.sidebar:
        seed = st.selectbox("Kalibrasi dari seed", seeds)
        alpha = st.selectbox("Target FPR", alphas,
                             format_func=lambda a: f"{a:.1%}")
        device = st.selectbox("Perangkat untuk Log-Rank dan Likelihood",
                              ("cpu", "cuda"), index=0)
    bundle = load_bundle(folder, int(seed), float(alpha))
    if int(config["max_tokens"]) != bundle.max_tokens:
        raise ValueError("max_tokens model dan hasil kalibrasi berbeda")
    needed_models = ("lm_model", "binoculars_observer", "binoculars_performer")
    if any(not config.get(key) for key in needed_models):
        raise ValueError("model_config.json harus menyebut ketiga ID model")
except (OSError, ValueError, KeyError, TypeError) as exc:
    st.error(f"Hasil kalibrasi atau konfigurasi model tidak valid: {exc}")
    st.stop()

st.write("Masukkan teks baru. Skor dihitung dari model yang sama dengan data kalibrasi, "
         "lalu dibandingkan dengan ambang tersimpan pada kelompok panjang teksnya.")
with st.form("uji_teks"):
    text = st.text_area("Teks untuk diuji", height=180,
                        placeholder="Tempel satu teks utuh di sini")
    submitted = st.form_submit_button("Uji teks", type="primary")

if submitted:
    if not text.strip():
        st.warning("Masukkan teks terlebih dahulu.")
    else:
        try:
            with st.spinner("Menghitung skor dari tiga detektor..."):
                lm = get_lm(str(config["lm_model"]), device)
                lm_scores = lm.score(text, bundle.max_tokens)
                binoculars = get_binoculars(
                    str(config["binoculars_observer"]),
                    str(config["binoculars_performer"]), bundle.max_tokens,
                    bool(config.get("binoculars_bfloat16", False)))
                b_score = binoculars.score(text, bundle.max_tokens)
                results = decisions(bundle, {"binoculars": b_score, **lm_scores})
        except Exception as exc:
            st.error(f"Penghitungan skor gagal: {type(exc).__name__}: {exc}")
            st.stop()
        results.insert(0, "uji_ke", st.session_state.get("uji_ke", 0) + 1)
        st.session_state["uji_ke"] = int(results.uji_ke.iloc[0])
        st.session_state["hasil_terakhir"] = results
        history = st.session_state.get("riwayat", [])
        history.append(results)
        st.session_state["riwayat"] = history

if "hasil_terakhir" in st.session_state:
    st.subheader("Enam hasil untuk teks terakhir")
    table = st.session_state["hasil_terakhir"].copy()
    for column in ("skor", "ambang", "waktu_detektor_ms"):
        table[column] = table[column].round(4 if column != "waktu_detektor_ms" else 1)
    st.dataframe(table, hide_index=True)
    if table.ambang.astype(float).eq(float("inf")).any():
        st.info("Ambang ∞ berarti kelompok kalibrasi terlalu kecil untuk target FPR ini. "
                "Keputusannya tidak menyatakan bahwa teks pasti ditulis manusia.")
    st.caption("Waktu Log-Rank dan Likelihood sama karena kedua skor berasal dari satu "
               "penghitungan model. Hasil deteksi merupakan indikasi, bukan bukti kepengarangan.")
    st.subheader("Riwayat sesi ini")
    all_results = pd.concat(st.session_state["riwayat"], ignore_index=True)
    st.dataframe(all_results, hide_index=True)
    st.download_button("Unduh tabel sesi sebagai CSV",
                       all_results.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_uji_mcp.csv", mime="text/csv")
