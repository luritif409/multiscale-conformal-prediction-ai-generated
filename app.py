"""Streamlit live inference for the calibrated experiment scenarios.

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


def default_results_dir() -> str:
    configured = os.environ.get("MCP_RESULTS_DIR")
    if configured:
        return configured
    for candidate in ("hasil_MAGE_LM_5000", "hasil_MAGE_5000", "hasil_penelitian",
                      "hasil_MAGE", "results", "hasil_demo"):
        if (Path(candidate) / "thresholds.csv").is_file():
            return candidate
    return "hasil_penelitian"


def read_model_config(folder: Path) -> tuple[dict, Path]:
    explicit = folder / "model_config.json"
    if explicit.is_file():
        return json.loads(explicit.read_text(encoding="utf-8")), explicit
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    scored_csv = Path(manifest["input"])
    metadata = Path(f"{scored_csv}.metadata.json")
    if metadata.is_file():
        return json.loads(metadata.read_text(encoding="utf-8")), metadata
    raise FileNotFoundError(
        f"model_config.json belum ada di {folder}. Metadata skor juga tidak ditemukan "
        f"di {metadata}. Salin metadata keluaran perintah score ke "
        f"{explicit}, lalu jalankan ulang aplikasi."
    )


@st.cache_resource(show_spinner="Memuat model Log-Rank dan Likelihood...")
def get_lm(model_id: str, device: str) -> LiveLM:
    return LiveLM(model_id, device)


@st.cache_resource(show_spinner="Memuat model Binoculars...")
def get_binoculars(observer: str, performer: str, max_tokens: int,
                   bfloat16: bool) -> LiveBinoculars:
    return LiveBinoculars(observer, performer, max_tokens, bfloat16)


st.set_page_config(page_title="Uji Teks MCP", page_icon="📄", layout="wide")
st.title("Uji Teks Buatan AI dengan MCP")
st.caption("Ketik teks, tekan Uji teks, lalu bandingkan detektor yang tersedia dengan dua metode kalibrasi.")

with st.sidebar:
    st.header("Pengaturan")
    folder = Path(st.text_input("Folder hasil kalibrasi", default_results_dir()))

st.subheader("Masukkan teks")
with st.form("uji_teks"):
    text = st.text_area("Teks untuk diuji", height=180,
                        placeholder="Tempel satu teks utuh di sini")
    submitted = st.form_submit_button("Uji teks", type="primary")

required = ["bins.csv", "thresholds.csv", "manifest.json"]
missing = [name for name in required if not (folder / name).is_file()]
if missing:
    message = (f"Belum bisa menghitung: folder '{folder}' belum berisi "
               + ", ".join(missing) + ". Jalankan tahap score dan run terlebih dahulu, "
               "lalu pilih folder hasil run pada panel kiri.")
    if submitted:
        st.error(message)
    else:
        st.info(message)
    st.stop()

try:
    config, config_source = read_model_config(folder)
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
    if any(name in bundle.detectors for name in ("logrank", "likelihood")) and not config.get("lm_model"):
        raise ValueError("Konfigurasi harus menyebut ID model LM")
    if "binoculars" in bundle.detectors and any(
        not config.get(key) for key in ("binoculars_observer", "binoculars_performer")
    ):
        raise ValueError("Konfigurasi harus menyebut kedua ID model Binoculars")
except (OSError, ValueError, KeyError, TypeError) as exc:
    st.error(f"Belum bisa menghitung: hasil kalibrasi atau konfigurasi model tidak valid: {exc}")
    st.stop()

st.success(f"Kalibrasi siap dari folder '{folder}'. Konfigurasi model: {config_source.name}.")
st.caption("Skor dihitung dari model yang sama dengan data kalibrasi dan dibandingkan "
           "dengan ambang pada kelompok panjang teksnya.")

if submitted:
    if not text.strip():
        st.warning("Masukkan teks terlebih dahulu.")
    else:
        try:
            with st.spinner(f"Menghitung skor dari {len(bundle.detectors)} detektor..."):
                scores = {}
                if any(name in bundle.detectors for name in ("logrank", "likelihood")):
                    lm = get_lm(str(config["lm_model"]), device)
                    scores.update({name: score for name, score in lm.score(text, bundle.max_tokens).items()
                                   if name in bundle.detectors})
                if "binoculars" in bundle.detectors:
                    binoculars = get_binoculars(
                        str(config["binoculars_observer"]),
                        str(config["binoculars_performer"]), bundle.max_tokens,
                        bool(config.get("binoculars_bfloat16", False)))
                    scores["binoculars"] = binoculars.score(text, bundle.max_tokens)
                results = decisions(bundle, scores)
        except Exception as exc:
            st.error(f"Penghitungan skor gagal: {type(exc).__name__}: {exc}")
            st.stop()
        results.insert(0, "uji_ke", st.session_state.get("uji_ke", 0) + 1)
        st.session_state["uji_ke"] = int(results.uji_ke.iloc[0])
        st.session_state["hasil_terakhir"] = results
        st.session_state["hasil_settings"] = (str(folder.resolve()), int(seed), float(alpha))
        history = st.session_state.get("riwayat", [])
        history.append(results)
        st.session_state["riwayat"] = history

if "hasil_terakhir" in st.session_state:
    current_settings = (str(folder.resolve()), int(seed), float(alpha))
    if st.session_state.get("hasil_settings") != current_settings:
        st.info("Pengaturan kalibrasi berubah. Tekan Uji teks lagi untuk melihat hasil "
                "dengan pengaturan saat ini.")
    else:
        st.subheader("Hasil pengujian teks")
        st.caption(f"Target FPR {alpha:.1%} · seed kalibrasi {seed} · "
                   f"{len(bundle.detectors)} detektor × dua metode = {2 * len(bundle.detectors)} keputusan")
        table = st.session_state["hasil_terakhir"].copy()
        for column in ("skor", "ambang", "waktu_detektor_ms"):
            table[column] = table[column].round(4 if column != "waktu_detektor_ms" else 1)
        visible = ["detektor", "panjang_token", "kelompok", "skor", "ambang", "keputusan"]
        left, right = st.columns(2)
        with left:
            st.markdown("**Baseline: kelompok lebar tetap**")
            st.dataframe(table.loc[table.metode.eq("fixed"), visible],
                         hide_index=True, use_container_width=True)
        with right:
            st.markdown("**Usulan: kelompok sampel seimbang**")
            st.dataframe(table.loc[table.metode.eq("balanced"), visible],
                         hide_index=True, use_container_width=True)
        with st.expander(f"Lihat tabel lengkap {2 * len(bundle.detectors)} skenario"):
            st.dataframe(table, hide_index=True, use_container_width=True)
        if table.ambang.astype(float).eq(float("inf")).any():
            st.info("Ambang ∞ berarti kelompok kalibrasi terlalu kecil untuk target FPR ini. "
                    "Keputusannya tidak menyatakan bahwa teks pasti ditulis manusia.")
        if {"logrank", "likelihood"} <= set(bundle.detectors):
            st.caption("Waktu Log-Rank dan Likelihood sama karena kedua skor berasal dari satu "
                       "penghitungan model.")
        st.caption("Hasil deteksi merupakan indikasi, bukan bukti kepengarangan.")

    with st.expander("Riwayat pengujian selama sesi ini"):
        all_results = pd.concat(st.session_state["riwayat"], ignore_index=True)
        st.dataframe(all_results, hide_index=True, use_container_width=True)
        st.download_button("Unduh riwayat sebagai CSV",
                           all_results.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_uji_mcp.csv", mime="text/csv")
