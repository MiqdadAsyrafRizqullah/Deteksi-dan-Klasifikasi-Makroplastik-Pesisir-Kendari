"""Clean, flat-palette Streamlit app with sidebar controls for Kendari Coastal Macroplastic PCD."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from pcd_engine import (
    CLASS_CATALOG,
    decode_uploaded_bytes,
    list_sample_images,
    load_trained_bundle,
    praproses_citra,
    read_image_path,
    resolve_project_paths,
    run_detection_pipeline,
    run_tahap1_noise_benchmark,
    run_whole_roi_pipeline,
    segmentasi_adaptif_lokal,
    segmentasi_hibrid_hsv_lab,
    segmentasi_kmeans_warna,
    segmentasi_otsu,
    sempurnakan_morfologi,
    watershed_pisah_objek,
)

st.set_page_config(
    page_title="PilahPesisir Kendari | Sistem Klasifikasi Makroplastik PCD",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Clean Flat Light Coastal CSS (Solid colors only, zero gradients, crisp type)
# ---------------------------------------------------------------------------
CLEAN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --bg-main: #FAF7F0;
    --bg-sidebar: #EDF3F1;
    --bg-card: #FFFFFF;
    --accent-teal: #0F766E;
    --accent-sky: #0369A1;
    --accent-amber: #B45309;
    --accent-coral: #BE123C;
    --ink-primary: #172B2E;
    --ink-muted: #51676B;
    --border-line: #D4E0DC;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink-primary);
}

.stApp {
    background-color: var(--bg-main);
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar);
    border-right: 1px solid var(--border-line);
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1240px;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
    color: var(--ink-primary);
    letter-spacing: -0.02em;
}

/* Header Banner - Flat solid card */
.header-band {
    background-color: #FFFFFF;
    border: 1px solid var(--border-line);
    border-left: 6px solid var(--accent-teal);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.1rem;
}

.header-tag {
    display: inline-block;
    background-color: #E6F3F1;
    color: #0F766E;
    border: 1px solid #C5E2DD;
    border-radius: 4px;
    padding: 0.18rem 0.55rem;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.header-title {
    margin: 0.45rem 0 0.25rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    color: #132528;
    line-height: 1.2;
}

.header-desc {
    margin: 0 0 0.85rem 0;
    font-size: 0.93rem;
    color: var(--ink-muted);
    max-width: 860px;
    line-height: 1.5;
}

.meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.meta-chip {
    background-color: #F5F9F8;
    border: 1px solid var(--border-line);
    border-radius: 6px;
    padding: 0.32rem 0.72rem;
    font-size: 0.81rem;
    font-weight: 600;
    color: #1D3B3F;
}

.meta-chip code, .meta-chip strong {
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent-teal);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background-color: #FFFFFF;
    padding: 0.35rem;
    border-radius: 8px;
    border: 1px solid var(--border-line);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 6px;
    padding: 0.5rem 1rem;
    font-weight: 600;
    font-size: 0.9rem;
    color: #465E62;
    background-color: transparent;
}

.stTabs [aria-selected="true"] {
    background-color: var(--accent-teal) !important;
    color: #FFFFFF !important;
}

/* Cards & KPIs */
.flat-card {
    background-color: #FFFFFF;
    border: 1px solid var(--border-line);
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.8rem;
}

.scope-note {
    background-color: #F4F9F8;
    border: 1px solid #C8E0DB;
    border-left: 4px solid var(--accent-teal);
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.9rem;
    font-size: 0.88rem;
    color: #213B3F;
    line-height: 1.48;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.7rem;
    margin-bottom: 0.95rem;
}

@media (max-width: 900px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.kpi-item {
    background-color: #FFFFFF;
    border: 1px solid var(--border-line);
    border-top: 3px solid var(--accent-teal);
    border-radius: 8px;
    padding: 0.78rem 0.9rem;
}

.kpi-item.sky { border-top-color: var(--accent-sky); }
.kpi-item.amber { border-top-color: var(--accent-amber); }
.kpi-item.coral { border-top-color: var(--accent-coral); }

.kpi-lbl {
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
}

.kpi-num {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #132528;
    margin: 0.12rem 0 0.08rem 0;
}

.kpi-sub {
    font-size: 0.77rem;
    color: var(--ink-muted);
}

.obj-card {
    background-color: #FFFFFF;
    border: 1px solid var(--border-line);
    border-left: 5px solid var(--accent-teal);
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
}

.tag-pill {
    display: inline-block;
    padding: 0.14rem 0.5rem;
    border-radius: 4px;
    font-size: 0.74rem;
    font-weight: 600;
    margin-right: 0.32rem;
    background-color: #EDF3F1;
    color: #1F3B3F;
    border: 1px solid #D4E0DC;
}

.tag-pill.accent {
    background-color: #E6F3F1;
    color: #0F766E;
    border-color: #C5E2DD;
}

.tag-pill.warn {
    background-color: #FEF3C7;
    color: #92400E;
    border-color: #FDE68A;
}

.stage-lbl {
    display: inline-block;
    background-color: #EDF3F1;
    color: #0F766E;
    border: 1px solid var(--border-line);
    border-radius: 4px;
    padding: 0.12rem 0.48rem;
    font-size: 0.74rem;
    font-weight: 700;
    margin-bottom: 0.35rem;
}

.stButton > button, .stDownloadButton > button {
    border-radius: 6px;
    font-weight: 600;
}
</style>
"""
st.markdown(CLEAN_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
PATHS = resolve_project_paths()


@st.cache_resource(show_spinner="Memuat model SVM & MobileNetV2...")
def get_model_bundle():
    if not PATHS["model_dir"]:
        return None
    cache_dir = PATHS["tugas_dir"] / "output_luaran_uas_pcd" / "cache"
    if not cache_dir.is_dir():
        cache_dir = PATHS["output_dir"] / "cache"
    return load_trained_bundle(PATHS["model_dir"], cache_dir=cache_dir)


@st.cache_data
def get_research_tables(output_dir_str: str | None) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    if not output_dir_str:
        return tables
    od = Path(output_dir_str)
    for key, fn in [
        ("psnr", "tabel_tahap1_psnr.csv"),
        ("ablation", "tabel_ablasi_ciri.csv"),
        ("models", "perbandingan_semua_model.csv"),
        ("raw_aug", "perbandingan_raw_vs_augmented.csv"),
        ("per_class", "laporan_metrik_per_kelas.csv"),
    ]:
        p = od / fn
        if p.is_file():
            tables[key] = pd.read_csv(p)

    tables["dataset_split"] = pd.DataFrame([
        {"Kelas": "01_botol_minuman", "Asli Latih": 123, "Augmentasi Train-Only": 0, "Asli Uji": 31, "Total": 154},
        {"Kelas": "02_gelas_cup", "Asli Latih": 149, "Augmentasi Train-Only": 0, "Asli Uji": 37, "Total": 186},
        {"Kelas": "03_kantong_kresek", "Asli Latih": 100, "Augmentasi Train-Only": 25, "Asli Uji": 25, "Total": 150},
        {"Kelas": "04_bungkus_snack", "Asli Latih": 138, "Augmentasi Train-Only": 0, "Asli Uji": 35, "Total": 173},
        {"Kelas": "05_sachet_kemasan", "Asli Latih": 164, "Augmentasi Train-Only": 0, "Asli Uji": 41, "Total": 205},
        {"Kelas": "06_styrofoam", "Asli Latih": 165, "Augmentasi Train-Only": 0, "Asli Uji": 41, "Total": 206},
        {"Kelas": "07_sedotan_plastik", "Asli Latih": 126, "Augmentasi Train-Only": 0, "Asli Uji": 31, "Total": 157},
        {"Kelas": "08_tutup_botol", "Asli Latih": 141, "Augmentasi Train-Only": 0, "Asli Uji": 35, "Total": 176},
        {"Kelas": "09_sendok_garpu", "Asli Latih": 123, "Augmentasi Train-Only": 0, "Asli Uji": 31, "Total": 154},
        {"Kelas": "10_botol_deterjen_sabun", "Asli Latih": 52, "Augmentasi Train-Only": 85, "Asli Uji": 13, "Total": 150},
    ])
    return tables


def rgb_to_png_bytes(rgb_img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_img).save(buf, format="PNG")
    return buf.getvalue()


def get_active_bgr(source_mode: str, uploaded_file, camera_file, sample_choice: str, samples: dict[str, Path]) -> tuple[np.ndarray | None, str]:
    if source_mode == "Unggah Foto" and uploaded_file is not None:
        return decode_uploaded_bytes(uploaded_file.getvalue(), max_dim=720), uploaded_file.name
    if source_mode == "Kamera" and camera_file is not None:
        return decode_uploaded_bytes(camera_file.getvalue(), max_dim=720), "tangkap_kamera.jpg"
    if source_mode == "Sampel Pesisir Kendari" and sample_choice in samples:
        p = samples[sample_choice]
        return read_image_path(p, max_dim=720), p.name
    return None, ""


bundle = get_model_bundle()
tables = get_research_tables(str(PATHS["output_dir"]) if PATHS["output_dir"] else None)
samples = list_sample_images(PATHS["data_dir"])

if bundle is None:
    st.error(
        "Folder `output_luaran_uas_pcd/model` belum ditemukan. Pastikan berkas model hasil pelatihan "
        "berada di workspace proyek."
    )
    st.stop()

MODE_SINGLE = "Utama: 1 Foto = 1 Item (Evaluasi 86,88%)"
MODE_MULTI = "Opsional: Multi-Objek (Segmentasi CCL)"

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Panel Pengujian Citra")
    st.caption("Kelompok 1 · Pengolahan Citra Digital UHO")

    st.markdown("### 1. Sumber Citra")
    source_options = ["Unggah Foto", "Sampel Pesisir Kendari", "Kamera"] if samples else ["Unggah Foto", "Kamera"]
    default_source = "Sampel Pesisir Kendari" if samples else "Unggah Foto"
    source_mode = st.radio(
        "Pilih sumber gambar",
        options=source_options,
        index=source_options.index(default_source),
    )

    uploaded_file = None
    camera_file = None
    sample_choice = ""

    if source_mode == "Unggah Foto":
        uploaded_file = st.file_uploader(
            "Pilih foto (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
    elif source_mode == "Kamera":
        camera_file = st.camera_input("Ambil foto sampah")
    else:
        def _on_sample_change():
            sel = st.session_state.get("sample_sel_box", "")
            st.session_state["analysis_mode_radio"] = (
                MODE_MULTI if sel.startswith("[Multi-Objek]") else MODE_SINGLE
            )

        sample_choice = st.selectbox(
            "Contoh foto lapangan:",
            list(samples.keys()),
            key="sample_sel_box",
            on_change=_on_sample_change,
        )

    st.markdown("---")
    st.markdown("### 2. Mode & Model Klasifikasi")
    analysis_mode = st.radio(
        "Mode Analisis",
        options=[MODE_SINGLE, MODE_MULTI],
        key="analysis_mode_radio",
        help=(
            "Mode Utama (1 Foto = 1 Item) sesuai dengan skema klasifikasi 10 kelas pada proyek PCD (akurasi 86,88%). "
            "Mode Multi-Objek bersifat opsional untuk mencoba menghitung beberapa benda terpisah dalam satu frame."
        ),
    )
    is_multi_mode = analysis_mode == MODE_MULTI

    model_opts = ["MobileNetV2 + SVM Head (86,88%)", "SVM Ciri PCD 71-Fitur (62,19%)"]
    if not bundle.get("has_cnn"):
        model_opts = ["SVM Ciri PCD 71-Fitur (62,19%)"]
    chosen_model_lbl = st.selectbox("Model Utama", model_opts)
    primary_model = "MobileNetV2" if chosen_model_lbl.startswith("MobileNetV2") else "SVM"

    min_conf = 30
    min_area_pct = 0.5
    filter_straw = True
    enhance_clear = True
    if is_multi_mode:
        st.markdown("#### Parameter Segmentasi Multi-Objek")
        min_conf = st.slider(
            "Ambang Keyakinan (%)",
            min_value=0,
            max_value=90,
            value=30,
            step=5,
            help="Geser ke kanan agar hanya menampilkan tebakan yang yakin; geser ke kiri jika objek belum muncul.",
        )
        min_area_pct = st.slider(
            "Luas Minimal Objek (%)",
            min_value=0.3,
            max_value=3.0,
            value=0.5,
            step=0.1,
            help="Geser ke kiri agar benda kecil/jauh ikut tertangkap; geser ke kanan untuk menyaring serpihan kecil.",
        )
        enhance_clear = st.toggle(
            "Tingkatkan deteksi plastik bening/putih",
            value=True,
            help="Membantu menangkap badan botol bening & kantong plastik putih di atas pasir agar kotak tidak terpotong.",
        )
        filter_straw = st.toggle(
            "Saring sedotan ber-aspect ratio < 2,0",
            value=True,
        )

    st.markdown("---")
    st.caption(
        "Catatan Skema UAS: Sistem dilatih sebagai **klasifier 10 kelas** (`1 foto = 1 item`, "
        "bukan detektor multi-objek YOLO/mAP). Gunakan foto 1 objek jarak dekat untuk hasil paling akurat."
    )

# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="header-band">
        <span class="header-tag">Proyek Akhir Pengolahan Citra Digital · Kelompok 1</span>
        <div class="header-title">Identifikasi & Klasifikasi Makroplastik Pesisir Kendari</div>
        <p class="header-desc">
            Implementasi alur empat tahap PCD — praproses <strong>CLAHE + Bilateral Filter</strong>,
            segmentasi <strong>Hibrid HSV-LAB</strong>, morfologi <strong>CCL &amp; Watershed</strong>, serta perbandingan
            <strong>SVM (71 Ciri Manual)</strong> dan <strong>MobileNetV2 + SVM Head</strong> pada 10 jenis sampah pesisir.
        </p>
        <div class="meta-strip">
            <span class="meta-chip">Dataset: <strong>1.711</strong> citra</span>
            <span class="meta-chip">Kelas: <strong>10</strong> kategori plastik</span>
            <span class="meta-chip">MobileNetV2: <strong>86,88%</strong></span>
            <span class="meta-chip">SVM 71-Ciri: <strong>62,19%</strong></span>
            <span class="meta-chip">Lokasi: Bungutoko · Al-Alam · Bat-Bat</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

active_bgr, active_name = get_active_bgr(source_mode, uploaded_file, camera_file, sample_choice, samples)

# ---------------------------------------------------------------------------
# Main Navigation Tabs (Clean plain labels, zero emojis)
# ---------------------------------------------------------------------------
tab_detect, tab_lab, tab_analytics, tab_guide = st.tabs([
    "Identifikasi Sampah",
    "Lab Eksperimen 4-Tahap PCD",
    "Evaluasi Riset (1.711 Citra)",
    "Katalog 10 Kelas & Tim",
])

# ===========================================================================
# TAB 1: IDENTIFIKASI SAMPAH
# ===========================================================================
with tab_detect:
    st.markdown(
        """
        <div class="scope-note">
            <strong>Panduan Uji Citra Baru:</strong> Sesuai syarat klasifikasi pada proyek UAS PCD,
            sistem ini diutamakan untuk <strong>1 foto = 1 item sampah utama</strong>
            (<em>Mode Utama</em>, akurasi uji <strong>86,88%</strong>). Mode <em>Multi-Objek (CCL)</em>
            disediakan sebagai fitur opsional untuk mencoba memisahkan 2–4 objek yang letaknya tidak bertumpuk.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_bgr is None:
        st.markdown(
            """
            <div class="flat-card" style="text-align:center; padding:2.5rem 1.5rem;">
                <h3 style="margin-top:0;">Belum Ada Citra Dipilih</h3>
                <p style="color:#51676B; max-width:500px; margin:0.4rem auto 0 auto;">
                    Pilih gambar melalui <strong>Panel Pengujian Citra</strong> di sidebar sebelah kiri
                    (unggah foto 1 item sampah, gunakan kamera, atau pilih salah satu sampel lapangan Kendari).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        if is_multi_mode:
            res = run_detection_pipeline(
                active_bgr,
                bundle=bundle,
                primary_model=primary_model,
                min_conf_pct=float(min_conf),
                min_area_ratio=float(min_area_pct) / 100.0,
                filter_short_straw=filter_straw,
                enhance_clear_plastic=enhance_clear,
            )
        else:
            res = run_whole_roi_pipeline(
                active_bgr,
                bundle=bundle,
                primary_model=primary_model,
            )

        objs = res["objects"]
        cov_pct = res["total_coverage_pct"]
        load_status = "Ringan" if cov_pct < 5 else ("Sedang" if cov_pct < 15 else "Padat")
        recyclable_cnt = sum(
            1
            for o in objs
            if "Bernilai Tinggi" in o["meta"].get("daur_ulang", "")
            or "Dapat" in o["meta"].get("daur_ulang", "")
        )

        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-item">
                    <div class="kpi-lbl">Mode Aktif</div>
                    <div class="kpi-num">{"Multi-Objek" if is_multi_mode else "1 Foto = 1 Item"}</div>
                    <div class="kpi-sub">{len(objs)} objek terklasifikasi</div>
                </div>
                <div class="kpi-item amber">
                    <div class="kpi-lbl">Tutupan Area Mask</div>
                    <div class="kpi-num">{cov_pct:.2f}%</div>
                    <div class="kpi-sub">Beban visual: <strong>{load_status}</strong></div>
                </div>
                <div class="kpi-item sky">
                    <div class="kpi-lbl">Potensi Daur Ulang</div>
                    <div class="kpi-num">{recyclable_cnt} / {len(objs)}</div>
                    <div class="kpi-sub">PET / PP / HDPE teridentifikasi</div>
                </div>
                <div class="kpi-item coral">
                    <div class="kpi-lbl">Waktu Inferensi</div>
                    <div class="kpi-num">{res["elapsed_ms"]:.0f} ms</div>
                    <div class="kpi-sub">{res["active_model"]}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        img_col, detail_col = st.columns([1.15, 1.0], gap="large")
        with img_col:
            st.image(
                res["annotated_rgb"],
                caption=f"Hasil Identifikasi — {active_name}",
                width="stretch",
            )
            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    "Unduh Gambar Hasil (PNG)",
                    data=rgb_to_png_bytes(res["annotated_rgb"]),
                    file_name=f"deteksi_{Path(active_name).stem}.png",
                    mime="image/png",
                    width="stretch",
                )
            with dl_c2:
                if objs:
                    df_dl = pd.DataFrame([
                        {
                            "Objek": f"#{o['obj_num']}",
                            "Kelas": o["kode_kelas"],
                            "Nama": o["nama_kelas"],
                            "Polimer": o["meta"].get("polimer", "-"),
                            "Confidence_%": o["confidence_pct"],
                            "SVM_Pred": o["svm_kelas"],
                            "SVM_Conf_%": o["svm_conf_pct"],
                            "Luas_px": o["luas_px"],
                            "Tutupan_%": o["tutupan_pct"],
                        }
                        for o in objs
                    ])
                    st.download_button(
                        "Unduh Ringkasan (CSV)",
                        data=df_dl.to_csv(index=False).encode("utf-8"),
                        file_name=f"laporan_{Path(active_name).stem}.csv",
                        mime="text/csv",
                        width="stretch",
                    )

        with detail_col:
            st.markdown("#### Hasil Klasifikasi & Detail Material")
            if not objs:
                st.warning(
                    "Tidak ada objek yang lolos ambang keyakinan/luas pada mode Multi-Objek. "
                    "Coba beralih ke mode **1 Foto = 1 Item** di sidebar atau turunkan slider filter."
                )
            else:
                for o in objs:
                    meta = o["meta"]
                    whex = meta.get("warna_hex", "#0F766E")
                    st.markdown(
                        f"""
                        <div class="obj-card" style="border-left-color:{whex};">
                            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                                <strong style="font-size:1.03rem;">#{o['obj_num']} · {o['nama_kelas']}</strong>
                                <span style="font-family:'JetBrains Mono',monospace; font-weight:700; color:{whex};">{o['confidence_pct']:.1f}%</span>
                            </div>
                            <div style="margin:0.4rem 0;">
                                <span class="tag-pill accent">{meta.get('polimer', '-')}</span>
                                <span class="tag-pill warn">{meta.get('daur_ulang', '-')}</span>
                                <span class="tag-pill">Tutupan {o['tutupan_pct']:.2f}% ({o['luas_px']:,} px)</span>
                            </div>
                            <div style="font-size:0.81rem; color:#51676B;">
                                Perbandingan — <strong>MobileNetV2:</strong> {o['cnn_kelas']} ({o['cnn_conf_pct']:.1f}%) |
                                <strong>SVM 71-Ciri:</strong> {o['svm_kelas']} ({o['svm_conf_pct']:.1f}%)
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with st.expander(f"Rincian Probabilitas Top-3 & Area ROI #{o['obj_num']}", expanded=(not is_multi_mode)):
                        p1, p2 = st.columns([0.8, 1.5])
                        with p1:
                            st.image(o["crop_rgb"], width="stretch")
                        with p2:
                            for cls_code, prob_v in o["top3"]:
                                lbl = CLASS_CATALOG.get(cls_code, {}).get("nama", cls_code)
                                st.progress(min(1.0, max(0.0, prob_v / 100.0)), text=f"{lbl}: {prob_v:.1f}%")

            if res["skipped"]:
                with st.expander(f"{len(res['skipped'])} kandidat latar tersaring oleh filter", expanded=False):
                    for sk in res["skipped"]:
                        sk_nama = CLASS_CATALOG.get(sk["kelas"], {}).get("nama", sk["kelas"])
                        st.caption(f"- {sk_nama} ({sk['conf']:.1f}%) — {sk['alasan']}")

            if is_multi_mode:
                st.info(
                    "Catatan Mode Multi-Objek (Opsional): Pemisahan banyak objek dalam satu foto masih "
                    "mengandalkan segmentasi warna klasik HSV-LAB tanpa detektor beranotasi kotak (YOLO). "
                    "Jika objek saling bertumpuk atau foto diambil dari jarak jauh, akurasi kotak dapat berkurang."
                )

        st.markdown("---")
        st.markdown("#### Visualisasi Hasil Antara 4 Tahap PCD")
        s1, s2, s3, s4 = st.columns(4, gap="small")
        with s1:
            st.markdown('<span class="stage-lbl">Tahap 1 · Praproses</span>', unsafe_allow_html=True)
            st.image(res["clean_rgb"], caption="CLAHE L* + Bilateral Filter", width="stretch")
        with s2:
            st.markdown('<span class="stage-lbl">Tahap 2 · Segmentasi HSV-LAB</span>', unsafe_allow_html=True)
            st.image(res["score_map"], caption="Peta Deviasi Latar (Border Prior)", width="stretch")
        with s3:
            st.markdown('<span class="stage-lbl">Tahap 3 · Morfologi & CCL</span>', unsafe_allow_html=True)
            st.image(res["clean_mask"], caption="Opening 5×5 + Closing 9×9", width="stretch")
        with s4:
            st.markdown('<span class="stage-lbl">Tahap 3a · Deteksi Tepi</span>', unsafe_allow_html=True)
            st.image(res["edges"], caption="Deteksi Tepi Canny Otomatis", width="stretch")


# ===========================================================================
# TAB 2: LAB EKSPERIMEN 4-TAHAP PCD
# ===========================================================================
with tab_lab:
    st.markdown("### Lab Uji Parameter 4-Tahap PCD")
    st.caption(
        "Simulasi langsung untuk tanya-jawab teknis (CPMK-1 & CPMK-2): ubah parameter CLAHE, ukuran kernel filter, "
        "metode segmentasi, elemen penstruktur morfologi, dan ambang Watershed pada citra terpilih di sidebar."
    )

    lab_sample = active_bgr
    if lab_sample is None and samples:
        first_p = next(iter(samples.values()))
        lab_sample = read_image_path(first_p, max_dim=480)

    if lab_sample is not None:
        lab_bgr = cv2.resize(
            lab_sample,
            (min(480, lab_sample.shape[1]), int(round(lab_sample.shape[0] * min(480, lab_sample.shape[1]) / lab_sample.shape[1]))),
            interpolation=cv2.INTER_AREA,
        )

        st.markdown("#### A. Tahap 1 — Pengaruh Kernel Filter terhadap PSNR & SSIM")
        lc1, lc2, lc3, lc4 = st.columns(4)
        with lc1:
            noise_sigma = st.slider("Derau Gaussian (sigma)", 5, 35, 18)
        with lc2:
            clip_lim = st.slider("CLAHE clipLimit", 1.0, 5.0, 2.0, step=0.5)
        with lc3:
            bil_d = st.select_slider("Diameter Bilateral (d)", options=[5, 7, 9, 13], value=5)
        with lc4:
            other_k = st.select_slider("Kernel Gaussian / Median", options=[3, 5, 9, 13], value=5)

        t1_res = run_tahap1_noise_benchmark(
            lab_bgr,
            noise_sigma=float(noise_sigma),
            clip_limit=float(clip_lim),
            bilateral_d=int(bil_d),
            gauss_k=int(other_k),
            median_k=int(other_k),
        )
        m_col, p_col = st.columns([1.0, 2.0], gap="medium")
        with m_col:
            st.dataframe(t1_res["metrics_df"], width="stretch", hide_index=True)
            best_row = t1_res["metrics_df"].sort_values("PSNR (dB)", ascending=False).iloc[0]
            st.success(f"Kualitas terbaik: **{best_row['Metode']}** (PSNR = {best_row['PSNR (dB)']} dB, SSIM = {best_row['SSIM']})")
        with p_col:
            img_keys = [k for k in t1_res["images"].keys() if k != "Asli (RGB)"]
            vcols = st.columns(len(img_keys))
            for idx_k, k_name in enumerate(img_keys):
                with vcols[idx_k]:
                    st.image(t1_res["images"][k_name], caption=k_name, width="stretch")

        st.markdown("---")
        st.markdown("#### B. Tahap 2 & 3 — Perbandingan Segmentasi, Morfologi, & Watershed")
        _, clean_lab = praproses_citra(lab_bgr, clip_limit=float(clip_lim), bilateral_d=int(bil_d))
        m_otsu = segmentasi_otsu(clean_lab)
        m_adap = segmentasi_adaptif_lokal(clean_lab)
        m_km = segmentasi_kmeans_warna(clean_lab, k=3)
        m_hyb, _ = segmentasi_hibrid_hsv_lab(clean_lab)

        s_c1, s_c2, s_c3, s_c4 = st.columns(4)
        for col_w, title_s, mask_s in [
            (s_c1, "1. Otsu Global (Grayscale)", m_otsu),
            (s_c2, "2. Adaptif Lokal (Gaussian)", m_adap),
            (s_c3, "3. K-Means (k=3, LAB+HSV)", m_km),
            (s_c4, "4. Hibrid HSV+LAB (Utama)", m_hyb),
        ]:
            with col_w:
                st.image(mask_s, caption=title_s, width="stretch")

        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            se_open = st.select_slider("SE Opening", options=[3, 5, 7, 9], value=5)
        with mc2:
            se_close = st.select_slider("SE Closing", options=[5, 7, 9, 11, 15], value=9)
        with mc3:
            ws_peak = st.slider("Watershed Peak Ratio", 0.30, 0.85, 0.55, step=0.05)

        _, _, _, m_fin, lab_objs = sempurnakan_morfologi(m_hyb, se_open=int(se_open), se_close=int(se_close), min_area_ratio=0.006)
        dist_tf, ws_labels = watershed_pisah_objek(m_fin, min_peak_ratio=float(ws_peak))
        ws_vis = np.zeros((*ws_labels.shape, 3), dtype=np.uint8)
        ws_vis[:, :] = (245, 248, 247)
        palette = [(15, 118, 110), (180, 83, 9), (3, 105, 161), (190, 18, 60), (21, 128, 61), (194, 65, 12)]
        for lid in np.unique(ws_labels):
            if lid <= 0:
                continue
            ws_vis[ws_labels == lid] = palette[(int(lid) - 1) % len(palette)]

        w1, w2, w3 = st.columns(3)
        with w1:
            st.image(m_fin, caption=f"Mask Bersih ({len(lab_objs)} komponen CCL)", width="stretch")
        with w2:
            dist_norm = (255 * dist_tf / (dist_tf.max() + 1e-5)).astype(np.uint8)
            st.image(cv2.applyColorMap(dist_norm, cv2.COLORMAP_OCEAN)[:, :, ::-1], caption="Distance Transform", width="stretch")
        with w3:
            n_ws = max(0, len(np.unique(ws_labels)) - 1)
            st.image(ws_vis, caption=f"Segmentasi Watershed ({n_ws} wilayah)", width="stretch")


# ===========================================================================
# TAB 3: EVALUASI RISET (1.711 CITRA)
# ===========================================================================
with tab_analytics:
    st.markdown("### Evaluasi Kuantitatif Dataset Pesisir Kendari (`1.711` Citra)")
    st.caption("Angka di bawah diambil langsung dari berkas CSV evaluasi aktual di `output_luaran_uas_pcd`.")

    st.markdown(
        """
        <div class="kpi-grid">
            <div class="kpi-item">
                <div class="kpi-lbl">Total Dataset</div>
                <div class="kpi-num">1.711</div>
                <div class="kpi-sub">1.601 asli + 110 aug train-only</div>
            </div>
            <div class="kpi-item sky">
                <div class="kpi-lbl">MobileNetV2 + SVM Head</div>
                <div class="kpi-num">86,88%</div>
                <div class="kpi-sub">F1 Macro 0,8604 (320 uji asli)</div>
            </div>
            <div class="kpi-item amber">
                <div class="kpi-lbl">SVM (71 Ciri PCD)</div>
                <div class="kpi-num">62,19%</div>
                <div class="kpi-sub">F1 Macro 0,6091 (CV 5-fold: 0,6387)</div>
            </div>
            <div class="kpi-item coral">
                <div class="kpi-lbl">Praproses Terbaik (d=5)</div>
                <div class="kpi-num">27,515 dB</div>
                <div class="kpi-sub">SSIM 0,8993 (Bilateral Filter)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        df_split = tables["dataset_split"].copy()
        df_split_m = df_split.melt(
            id_vars="Kelas",
            value_vars=["Asli Latih", "Augmentasi Train-Only", "Asli Uji"],
            var_name="Subset",
            value_name="Jumlah",
        )
        fig_split = px.bar(
            df_split_m,
            y="Kelas",
            x="Jumlah",
            color="Subset",
            orientation="h",
            title="Distribusi 10 Kelas & Split 80/20 Anti-Leakage",
            color_discrete_map={
                "Asli Latih": "#0F766E",
                "Augmentasi Train-Only": "#D97706",
                "Asli Uji": "#0284C7",
            },
        )
        fig_split.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font_color="#172B2E",
            legend_title_text="",
            margin=dict(l=10, r=10, t=45, b=10),
            yaxis=dict(autorange="reversed"),
        )
        fig_split.add_vline(x=150, line_dash="dash", line_color="#BE123C", annotation_text="Target min. 150")
        st.plotly_chart(fig_split, width="stretch")

    with ch2:
        if "ablation" in tables:
            df_ab = tables["ablation"].copy()
            df_ab["Akurasi (%)"] = (df_ab["Akurasi_SVM"] * 100).round(2)
            fig_ab = px.bar(
                df_ab,
                x="Akurasi (%)",
                y="Kombinasi_Ciri",
                orientation="h",
                text="Akurasi (%)",
                title="Uji Ablasi Ciri SVM (Warna, Tekstur, Bentuk)",
                color_discrete_sequence=["#0F766E"],
            )
            fig_ab.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_ab.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font_color="#172B2E",
                xaxis_range=[0, 76],
                margin=dict(l=10, r=15, t=45, b=10),
            )
            st.plotly_chart(fig_ab, width="stretch")

    ch3, ch4 = st.columns(2, gap="medium")
    with ch3:
        if "per_class" in tables:
            df_pc = tables["per_class"].copy()
            df_pc["F1 (%)"] = (df_pc["F1_Score"] * 100).round(1)
            fig_pc = px.bar(
                df_pc,
                x="Kelas",
                y="F1 (%)",
                color="Model",
                barmode="group",
                title="Perbandingan F1-Score Per Kelas: SVM vs MobileNetV2",
                color_discrete_map={
                    "SVM (Ciri PCD)": "#D97706",
                    "MobileNetV2 + SVM Head": "#0F766E",
                },
            )
            fig_pc.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font_color="#172B2E",
                xaxis_tickangle=-32,
                legend_title_text="",
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_pc, width="stretch")

    with ch4:
        if "raw_aug" in tables:
            df_ra = tables["raw_aug"].copy()
            df_ra["Akurasi (%)"] = (df_ra["Akurasi"] * 100).round(2)
            fig_ra = px.bar(
                df_ra,
                x="Model",
                y="Akurasi (%)",
                color="Skenario_Latih",
                barmode="group",
                text="Akurasi (%)",
                title="Pengaruh Augmentasi Train-Only (1.281 Asli vs 1.391 Total)",
                color_discrete_map={
                    "Raw-Only (1281 asli)": "#94A3B8",
                    "+Augmented Train-Only (1391 total)": "#0369A1",
                },
            )
            fig_ra.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_ra.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font_color="#172B2E",
                yaxis_range=[0, 102],
                legend_title_text="",
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_ra, width="stretch")

    if PATHS["output_dir"] and (PATHS["output_dir"] / "tahap4_confusion_matrix_svm_vs_mobilenetv2.png").is_file():
        with st.expander("Confusion Matrix Perbandingan (SVM vs MobileNetV2)", expanded=True):
            st.image(
                str(PATHS["output_dir"] / "tahap4_confusion_matrix_svm_vs_mobilenetv2.png"),
                caption="Confusion Matrix pada 320 Citra Uji Asli (SVM 62,19% vs MobileNetV2 86,88%)",
                width="stretch",
            )


# ===========================================================================
# TAB 4: KATALOG 10 KELAS & PROFIL TIM
# ===========================================================================
with tab_guide:
    st.markdown("### Katalog 10 Kelas Makroplastik & Profil Penelitian")
    filter_recycle = st.radio(
        "Filter Status Daur Ulang",
        options=["Semua", "Bernilai Tinggi", "Dapat Didaur Ulang", "Residu / Sulit"],
        horizontal=True,
    )

    items_to_show = []
    for code, info in CLASS_CATALOG.items():
        status = info["daur_ulang"]
        if (
            filter_recycle == "Semua"
            or (filter_recycle == "Bernilai Tinggi" and "Bernilai Tinggi" in status)
            or (filter_recycle == "Dapat Didaur Ulang" and ("Dapat" in status or "Pilah" in status))
            or (filter_recycle == "Residu / Sulit" and ("Residu" in status or "Sulit" in status or "Terbatas" in status))
        ):
            items_to_show.append((code, info))

    for row_start in range(0, len(items_to_show), 2):
        c_left, c_right = st.columns(2, gap="medium")
        for col_target, pair in zip([c_left, c_right], items_to_show[row_start:row_start + 2]):
            code, info = pair
            with col_target:
                st.markdown(
                    f"""
                    <div class="flat-card" style="border-top:4px solid {info['warna_hex']};">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="font-size:1.02rem;">{info['nama']}</strong>
                            <code style="font-size:0.78rem; color:#0F766E;">{code}</code>
                        </div>
                        <div style="margin:0.4rem 0;">
                            <span class="tag-pill accent">{info['polimer']}</span>
                            <span class="tag-pill warn">{info['daur_ulang']}</span>
                            <span class="tag-pill">Urai: {info['estimasi_urai']}</span>
                        </div>
                        <p style="margin:0.3rem 0 0 0; font-size:0.87rem; color:#455C60; line-height:1.45;">
                            {info['ciri_visual']}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("---")
    p_left, p_right = st.columns(2, gap="medium")
    with p_left:
        st.markdown(
            """
            <div class="flat-card">
                <h4 style="margin-top:0;">Tim Peneliti — Kelompok 1 (Topik 10)</h4>
                <p style="margin:0.3rem 0;">1. <strong>Miqdad Asyraf Rizqullah</strong> (<code>E1E124041</code>)</p>
                <p style="margin:0.3rem 0;">2. <strong>Diva Pratiwi Sarmudin</strong> (<code>E1E124031</code>)</p>
                <p style="margin:0.3rem 0;">3. <strong>Annisa Nurul Faizah</strong> (<code>E1E124057</code>)</p>
                <p style="margin:0.65rem 0 0 0; font-size:0.87rem; color:#51676B;">
                    Jurusan Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo<br/>
                    Dosen Pengampu: <strong>Rizal Adi Saputra, S.T., M.Kom.</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_right:
        st.markdown(
            """
            <div class="flat-card">
                <h4 style="margin-top:0;">Lokasi Akuisisi & Protokol Anti-Leakage</h4>
                <p style="margin:0.3rem 0;">- Pantai Pulau Kelapa Bungutoko, Kendari</p>
                <p style="margin:0.3rem 0;">- Masjid Al-Alam Kendari &amp; area Bat-Bat</p>
                <p style="margin:0.3rem 0;">- Pengambilan data: 26 Nov, 28 Nov, 4 Des, &amp; 8 Des 2026</p>
                <p style="margin:0.5rem 0 0 0; font-size:0.86rem; color:#51676B;">
                    Split 80/20 mengunci seluruh 77 berkas sumber augmentasi dan grup foto <code>IMG_XXXX</code>
                    di data latih sehingga 320 citra uji 100% asli dan bebas kebocoran data.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
