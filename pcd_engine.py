"""Core image processing, feature extraction, and inference engine for Kendari Coastal Macroplastic Detection."""

from __future__ import annotations

import os
import tempfile
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import binary_fill_holes
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from skimage.segmentation import watershed

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]

CLASS_CATALOG: dict[str, dict[str, Any]] = {
    "01_botol_minuman": {
        "nama": "Botol Minuman",
        "polimer": "PET (Kode #1)",
        "daur_ulang": "Bernilai Tinggi",
        "warna_hex": "#0EA5E9",
        "warna_rgb": (14, 165, 233),
        "estimasi_urai": "~450 tahun",
        "ciri_visual": "Silinder transparan/bening berulir, sering masih bertutup atau berlabel merek.",
    },
    "02_gelas_cup": {
        "nama": "Gelas Cup Plastik",
        "polimer": "PP (Kode #5)",
        "daur_ulang": "Dapat Didaur Ulang",
        "warna_hex": "#06B6D4",
        "warna_rgb": (6, 182, 212),
        "estimasi_urai": "~50–100 tahun",
        "ciri_visual": "Kerucut terpancung tipis dengan bibir gelas melingkar dan sablon/tutup plastik.",
    },
    "03_kantong_kresek": {
        "nama": "Kantong Kresek",
        "polimer": "HDPE / LDPE (#2/#4)",
        "daur_ulang": "Perlu Pilah Kering",
        "warna_hex": "#10B981",
        "warna_rgb": (16, 185, 129),
        "estimasi_urai": "~20–100 tahun",
        "ciri_visual": "Lembaran plastik berlipat/mengkerut dengan pantulan cahaya tidak rata.",
    },
    "04_bungkus_snack": {
        "nama": "Bungkus Snack",
        "polimer": "Multilayer OPP/Metalized (#7)",
        "daur_ulang": "Residu / Sulit Didaur",
        "warna_hex": "#F59E0B",
        "warna_rgb": (245, 158, 11),
        "estimasi_urai": ">100 tahun",
        "ciri_visual": "Kemasan fleksibel berukuran sedang-besar dengan warna cerah dan saturasi tinggi.",
    },
    "05_sachet_kemasan": {
        "nama": "Sachet Kemasan",
        "polimer": "Multilayer Laminasi (#7)",
        "daur_ulang": "Residu / Ecobrick",
        "warna_hex": "#F97316",
        "warna_rgb": (249, 115, 22),
        "estimasi_urai": ">100 tahun",
        "ciri_visual": "Kemasan pipih kecil bermotif mengkilap untuk kopi, sampo, atau bumbu instan.",
    },
    "06_styrofoam": {
        "nama": "Styrofoam / Busa",
        "polimer": "PS / EPS (Kode #6)",
        "daur_ulang": "Sulit / Mudah Hancur",
        "warna_hex": "#64748B",
        "warna_rgb": (100, 116, 139),
        "estimasi_urai": ">500 tahun",
        "ciri_visual": "Putih buram berbutir kasar, sangat kontras terhadap pasir cokelat atau batu gelap.",
    },
    "07_sedotan_plastik": {
        "nama": "Sedotan Plastik",
        "polimer": "PP (Kode #5)",
        "daur_ulang": "Sulit Terpilah",
        "warna_hex": "#EC4899",
        "warna_rgb": (236, 72, 153),
        "estimasi_urai": "~200 tahun",
        "ciri_visual": "Batang tipis memanjang dengan rasio aspek sangat tinggi dan circularity rendah.",
    },
    "08_tutup_botol": {
        "nama": "Tutup Botol",
        "polimer": "HDPE / PP (#2/#5)",
        "daur_ulang": "Bernilai Tinggi",
        "warna_hex": "#E11D48",
        "warna_rgb": (225, 29, 72),
        "estimasi_urai": "~400 tahun",
        "ciri_visual": "Cakram kecil berwarna pekat dengan tingkat kebulatan (circularity) tertinggi.",
    },
    "09_sendok_garpu": {
        "nama": "Sendok & Garpu Plastik",
        "polimer": "PS / PP (#5/#6)",
        "daur_ulang": "Terbatas",
        "warna_hex": "#84CC16",
        "warna_rgb": (132, 204, 22),
        "estimasi_urai": "~200–400 tahun",
        "ciri_visual": "Cenderung putih/bening dengan saturasi rendah dan bentuk memanjang bercabang.",
    },
    "10_botol_deterjen_sabun": {
        "nama": "Botol Deterjen / Sabun",
        "polimer": "HDPE Tebal (Kode #2)",
        "daur_ulang": "Bernilai Tinggi",
        "warna_hex": "#0F766E",
        "warna_rgb": (15, 118, 110),
        "estimasi_urai": "~450 tahun",
        "ciri_visual": "Dinding tebal tidak tembus pandang, permukaan relatif halus dengan solidity tinggi.",
    },
}


def resolve_project_paths() -> dict[str, Path | None]:
    """Locate output artifacts and sample coastal dataset directories."""
    app_dir = Path(__file__).resolve().parent
    project_root = app_dir.parent.parent  # /Users/rafly/citra digital
    tugas_dir = app_dir.parent            # /Users/rafly/citra digital/TUGAS AKHIR CITRA

    output_candidates = [
        app_dir / "output_luaran_uas_pcd",
        project_root / "output_luaran_uas_pcd",
        tugas_dir / "output_luaran_uas_pcd",
    ]
    output_dir = next((p for p in output_candidates if (p / "model").is_dir()), None)

    data_candidates = [
        app_dir / "samples",
        tugas_dir / "DATA CITRA",
        project_root / "DATA CITRA",
    ]
    data_dir = next((p for p in data_candidates if p.is_dir()), None)

    return {
        "app_dir": app_dir,
        "tugas_dir": tugas_dir,
        "project_root": project_root,
        "output_dir": output_dir,
        "model_dir": (output_dir / "model") if output_dir else None,
        "data_dir": data_dir,
    }


def list_sample_images(data_dir: Path | None) -> dict[str, Path]:
    """Build curated ready-to-test coastal waste samples for all 10 classes + multi-object."""
    if not data_dir or not data_dir.is_dir():
        return {}

    candidates = [
        ("01 · Botol Minuman (IMG_4172)", "sampah 1/01_botol_minuman/IMG_4172.JPG"),
        ("02 · Gelas Cup Plastik (IMG_4168)", "sampah 1/02_gelas_cup/IMG_4168.JPG"),
        ("03 · Kantong Kresek (IMG_4173)", "sampah 1/03_kantong_kresek/IMG_4173.JPG"),
        ("04 · Bungkus Snack Qtela (IMG_4241)", "sampah 1/04_bungkus_snack/IMG_4241.JPG"),
        ("05 · Sachet Kemasan (IMG_5177)", "sampah 3/05_sachet_kemasan/IMG_5177.JPG"),
        ("06 · Styrofoam Putih (IMG_4185)", "sampah 1/06_styrofoam/IMG_4185.JPG"),
        ("07 · Sedotan Plastik (IMG_4670)", "Sampah 2/07_sedotan_plastik/IMG_4670.JPG"),
        ("08 · Tutup Botol (IMG_0090)", "sampah drive/08_tutup_botol/IMG_0090.JPG"),
        ("09 · Sendok & Garpu (IMG_4682)", "Sampah 2/09_sendok_garpu/IMG_4682.JPG"),
        ("10 · Botol Deterjen / Sabun (IMG_5158)", "sampah 3/10_botol_deterjen_sabun/IMG_5158.JPG"),
        ("[Multi-Objek] Sampel Lapangan (IMG_4256)", "contoh_uji/IMG_4256.JPG"),
    ]
    found: dict[str, Path] = {}
    for label, rel_path in candidates:
        full_p = data_dir / rel_path
        flat_p = data_dir / Path(rel_path).name
        if full_p.is_file():
            found[label] = full_p
        elif flat_p.is_file():
            found[label] = flat_p

    # Fallback: add first valid image from contoh_uji or class folders if exact names absent
    if not found:
        for folder in [data_dir / "contoh_uji", data_dir / "sampah drive", data_dir / "sampah 1"]:
            if not folder.is_dir():
                continue
            for p in sorted(folder.rglob("*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("."):
                    found[f"Sampel: {p.parent.name}/{p.name}"] = p
                    if len(found) >= 5:
                        return found
    return found


def decode_uploaded_bytes(raw_bytes: bytes, max_dim: int = 720) -> np.ndarray:
    """Decode uploaded image bytes with EXIF auto-orientation to BGR numpy array."""
    import io

    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.array(im)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return resize_max_dim(bgr, max_dim=max_dim)


def read_image_path(path: str | Path, max_dim: int = 720) -> np.ndarray:
    """Read image file from disk with EXIF handling and bounded max dimension."""
    p = str(path)
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.array(im)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return resize_max_dim(bgr, max_dim=max_dim)


def resize_max_dim(bgr: np.ndarray, max_dim: int = 720) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(max_dim / max(w, h), 1.0)
    if scale < 1.0:
        bgr = cv2.resize(
            bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return bgr


def praproses_citra(
    img_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
    bilateral_d: int = 9,
    sigma_color: float = 75,
    sigma_space: float = 75,
) -> tuple[np.ndarray, np.ndarray]:
    """Tahap 1: Konversi LAB -> CLAHE kanal L* -> Bilateral Filter."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_clahe = clahe.apply(l_ch)
    bgr_clahe = cv2.cvtColor(cv2.merge([l_clahe, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    bgr_clean = cv2.bilateralFilter(
        bgr_clahe,
        d=int(bilateral_d),
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space,
    )
    return bgr_clahe, bgr_clean


def segmentasi_otsu(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([th[0, :], th[-1, :], th[:, 0], th[:, -1]])
    if np.mean(border > 0) > 0.55:
        th = cv2.bitwise_not(th)
    return th


def segmentasi_adaptif_lokal(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 7
    )


def segmentasi_kmeans_warna(img_bgr: np.ndarray, k: int = 3) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    feat = np.dstack([lab[:, :, 0], lab[:, :, 1], lab[:, :, 2], hsv[:, :, 1]]).reshape(-1, 4).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, _ = cv2.kmeans(feat, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    label_map = labels.reshape(img_bgr.shape[:2])

    h, w = label_map.shape
    pad_mask = np.zeros((h, w), dtype=bool)
    b = max(4, min(h, w) // 16)
    pad_mask[:b, :] = True
    pad_mask[-b:, :] = True
    pad_mask[:, :b] = True
    pad_mask[:, -b:] = True
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[h // 4:3 * h // 4, w // 4:3 * w // 4] = True

    best_cluster, best_score = 0, -1e9
    for cid in range(k):
        cm = label_map == cid
        fg_ratio = cm[center_mask].mean() - 0.8 * cm[pad_mask].mean()
        if fg_ratio > best_score:
            best_score = fg_ratio
            best_cluster = cid
    return (label_map == best_cluster).astype(np.uint8) * 255


def segmentasi_hibrid_hsv_lab(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tahap 2 Utama: deviasi kromatik LAB + saturasi HSV + kecerahan positif + penekan bayangan."""
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    b = max(6, min(h, w) // 14)
    border_pts = np.vstack([
        lab[:b, :, :].reshape(-1, 3),
        lab[-b:, :, :].reshape(-1, 3),
        lab[:, :b, :].reshape(-1, 3),
        lab[:, -b:, :].reshape(-1, 3),
    ])
    bg_med = np.median(border_pts, axis=0)

    chroma_dist = np.sqrt((lab[:, :, 1] - bg_med[1]) ** 2 + (lab[:, :, 2] - bg_med[2]) ** 2)
    lum_pos = np.maximum(0.0, lab[:, :, 0] - bg_med[0])
    lum_neg = np.maximum(0.0, bg_med[0] - lab[:, :, 0])
    sat = hsv[:, :, 1]

    score = (
        0.45 * (chroma_dist / (np.percentile(chroma_dist, 98) + 1e-5))
        + 0.30 * (sat / 255.0)
        + 0.23 * (lum_pos / (np.percentile(lum_pos, 98) + 1e-5))
        + 0.02 * (lum_neg / (np.percentile(lum_neg, 98) + 1e-5))
    )

    dark_shadow = (lab[:, :, 0] < (bg_med[0] - 18.0)) & (sat < 55.0)
    score[dark_shadow] *= 0.20

    score_u8 = np.clip(score * 255.0 / (np.percentile(score, 99.5) + 1e-5), 0, 255).astype(np.uint8)
    _, mask_hsv_lab = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask_hsv_lab, score_u8


def segmentasi_hibrid_multi(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Varian Multi-Objek: max-fusion skor warna jenuh dan plastik bening/putih netral."""
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    b = max(6, min(h, w) // 14)
    border_pts = np.vstack([
        lab[:b, :, :].reshape(-1, 3),
        lab[-b:, :, :].reshape(-1, 3),
        lab[:, :b, :].reshape(-1, 3),
        lab[:, -b:, :].reshape(-1, 3),
    ])
    bg_med = np.median(border_pts, axis=0)

    chroma = np.sqrt((lab[:, :, 1] - bg_med[1]) ** 2 + (lab[:, :, 2] - bg_med[2]) ** 2)
    lum_pos = np.maximum(0.0, lab[:, :, 0] - bg_med[0])
    sat = hsv[:, :, 1]

    chroma_n = chroma / (np.percentile(chroma, 98) + 1e-5)
    sat_n = sat / 255.0
    lum_n = lum_pos / (np.percentile(lum_pos, 98) + 1e-5)

    neutral_dev = np.sqrt((lab[:, :, 1] - 128.0) ** 2 + (lab[:, :, 2] - 128.0) ** 2)
    bg_warmth = np.sqrt((bg_med[1] - 128.0) ** 2 + (bg_med[2] - 128.0) ** 2)
    less_warm_bright = np.maximum(0.0, bg_warmth - neutral_dev) / max(bg_warmth, 8.0)

    score_plus = np.maximum(
        0.55 * chroma_n + 0.45 * sat_n,
        0.65 * lum_n + 0.35 * less_warm_bright * (lum_n > 0.15),
    )
    dark_shadow = (lab[:, :, 0] < (bg_med[0] - 18.0)) & (sat < 55.0)
    score_plus[dark_shadow] *= 0.20

    score_u8 = np.clip(score_plus * 255.0 / (np.percentile(score_plus, 99.5) + 1e-5), 0, 255).astype(np.uint8)
    _, mask_multi = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask_multi, score_u8


def deteksi_tepi_canny_auto(img_bgr: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    v = np.median(gray)
    lo = int(max(10, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lo, hi)


def sempurnakan_morfologi(
    mask_raw: np.ndarray,
    se_open: int = 5,
    se_close: int = 9,
    min_area_ratio: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Tahap 3: Opening -> Closing -> Binary Fill Holes -> Filter Area + CCL."""
    h, w = mask_raw.shape[:2]
    total_area = h * w

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se_open, se_open))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se_close, se_close))

    m_open = cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, k_open)
    m_close = cv2.morphologyEx(m_open, cv2.MORPH_CLOSE, k_close)
    m_fill = binary_fill_holes(m_close > 0).astype(np.uint8) * 255

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(m_fill, connectivity=8)
    clean_mask = np.zeros_like(m_fill)
    valid_objs: list[dict[str, Any]] = []
    min_px = max(80, int(min_area_ratio * total_area))

    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= min_px:
            clean_mask[labels == cid] = 255
            valid_objs.append({
                "id": len(valid_objs) + 1,
                "x": int(stats[cid, cv2.CC_STAT_LEFT]),
                "y": int(stats[cid, cv2.CC_STAT_TOP]),
                "w": int(stats[cid, cv2.CC_STAT_WIDTH]),
                "h": int(stats[cid, cv2.CC_STAT_HEIGHT]),
                "area": area,
                "cx": float(centroids[cid][0]),
                "cy": float(centroids[cid][1]),
                "mask_comp": (labels == cid).astype(np.uint8),
            })

    if not valid_objs and num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_id = int(np.argmax(areas)) + 1
        if stats[best_id, cv2.CC_STAT_AREA] > 30:
            clean_mask[labels == best_id] = 255
            valid_objs.append({
                "id": 1,
                "x": int(stats[best_id, cv2.CC_STAT_LEFT]),
                "y": int(stats[best_id, cv2.CC_STAT_TOP]),
                "w": int(stats[best_id, cv2.CC_STAT_WIDTH]),
                "h": int(stats[best_id, cv2.CC_STAT_HEIGHT]),
                "area": int(stats[best_id, cv2.CC_STAT_AREA]),
                "cx": float(centroids[best_id][0]),
                "cy": float(centroids[best_id][1]),
                "mask_comp": (labels == best_id).astype(np.uint8),
            })

    return m_open, m_close, m_fill, clean_mask, valid_objs


def watershed_pisah_objek(clean_mask: np.ndarray, min_peak_ratio: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
    """Memisahkan komponen berdekatan menggunakan Distance Transform + Watershed."""
    dist = cv2.distanceTransform((clean_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return dist, np.zeros_like(clean_mask, dtype=np.int32)
    _, sure_fg = cv2.threshold(dist, min_peak_ratio * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    _, markers = cv2.connectedComponents(sure_fg)
    labels_ws = watershed(-dist, markers, mask=(clean_mask > 0))
    return dist, labels_ws


def ekstrak_fitur_roi(img_clean: np.ndarray, clean_mask: np.ndarray) -> np.ndarray:
    """Ekstraksi tepat 71 fitur Warna + Tekstur (GLCM/LBP/Edge) + Bentuk untuk model SVM."""
    h, w = img_clean.shape[:2]
    total_px = float(h * w)

    roi_bool = clean_mask > 0
    if roi_bool.mean() < 0.015:
        roi_bool = np.zeros((h, w), dtype=bool)
        roi_bool[h // 6:5 * h // 6, w // 6:5 * w // 6] = True

    hsv = cv2.cvtColor(img_clean, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(img_clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    channels = [hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]]
    feats_color: list[float] = []
    for ch in channels:
        vals = ch[roi_bool]
        feats_color.extend([
            float(np.mean(vals)),
            float(np.std(vals)),
            float(np.percentile(vals, 25)),
            float(np.percentile(vals, 75)),
        ])

    h_hist, _ = np.histogram(hsv[:, :, 0][roi_bool], bins=12, range=(0, 180))
    s_hist, _ = np.histogram(hsv[:, :, 1][roi_bool], bins=4, range=(0, 256))
    h_hist = h_hist.astype(np.float32) / (h_hist.sum() + 1e-5)
    s_hist = s_hist.astype(np.float32) / (s_hist.sum() + 1e-5)
    feats_color.extend([float(v) for v in h_hist] + [float(v) for v in s_hist])

    ys, xs = np.where(roi_bool)
    y1, y2 = max(0, int(ys.min())), min(h, int(ys.max()) + 1)
    x1, x2 = max(0, int(xs.min())), min(w, int(xs.max()) + 1)
    gray_full = cv2.cvtColor(img_clean, cv2.COLOR_BGR2GRAY)
    gray_roi = gray_full[y1:y2, x1:x2]
    if gray_roi.shape[0] < 16 or gray_roi.shape[1] < 16:
        gray_roi = gray_full
    gray_roi_rs = cv2.resize(gray_roi, (96, 96), interpolation=cv2.INTER_AREA)

    gray_q = (gray_roi_rs // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    feats_tex: list[float] = []
    for d_idx in range(2):
        for prop in GLCM_PROPS:
            feats_tex.append(float(graycoprops(glcm, prop)[d_idx, :].mean()))

    lbp = local_binary_pattern(gray_roi_rs, P=8, R=1, method="uniform")
    hist_lbp, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    feats_tex.extend([float(v) for v in hist_lbp])

    edges_full = deteksi_tepi_canny_auto(img_clean)
    feats_tex.extend([float((edges_full[roi_bool] > 0).mean()), float((edges_full > 0).mean())])

    fg_ratio = float((clean_mask > 0).mean())
    cnts, _ = cv2.findContours((clean_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(c))
        perim = float(cv2.arcLength(c, True)) + 1e-5
        _, _, bw, bh = cv2.boundingRect(c)
        aspect_ratio = float(max(bw, bh)) / (min(bw, bh) + 1e-5)
        circularity = float(4.0 * np.pi * area / (perim ** 2))
        hull = cv2.convexHull(c)
        hull_area = float(cv2.contourArea(hull)) + 1e-5
        solidity = float(area / hull_area)
        extent = float(area / (bw * bh + 1e-5))
        largest_ratio = float(area / total_px)
        perim_area_ratio = float(perim / (area + 1.0))
    else:
        largest_ratio, aspect_ratio, circularity, solidity, extent, perim_area_ratio = 0.0, 1.0, 0.0, 0.0, 0.0, 0.0

    feats_shape = [fg_ratio, largest_ratio, aspect_ratio, circularity, solidity, extent, perim_area_ratio]
    vec = np.array(feats_color + feats_tex + feats_shape, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _load_mobilenetv2_compatible(model_dir: Path, cache_dir: Path | None = None):
    """Load MobileNetV2 base safely across Keras versions via weights fallback."""
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.models import load_model

    path_base = model_dir / "mobilenetv2_base.keras"
    if not path_base.is_file():
        return None

    try:
        return load_model(str(path_base), compile=False)
    except Exception:
        base = MobileNetV2(weights=None, include_top=False, pooling="avg", input_shape=(224, 224, 3))
        with zipfile.ZipFile(path_base, "r") as z:
            if "model.weights.h5" in z.namelist():
                weights_bytes = z.read("model.weights.h5")
                fd, tmp_w = tempfile.mkstemp(suffix=".weights.h5")
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(weights_bytes)
                    base.load_weights(tmp_w)
                    return base
                finally:
                    if os.path.exists(tmp_w):
                        os.remove(tmp_w)

        if cache_dir and (cache_dir / "mobilenet_v2_no_top.h5").is_file():
            base.load_weights(str(cache_dir / "mobilenet_v2_no_top.h5"))
            return base
        raise


def load_trained_bundle(model_dir: Path, cache_dir: Path | None = None) -> dict[str, Any]:
    """Load saved SVM PCD and MobileNetV2 + SVM Head models."""
    svm_bundle = joblib.load(model_dir / "svm_ciri_pcd.joblib")
    bundle: dict[str, Any] = {
        "scaler_svm": svm_bundle["scaler"],
        "svm_model": svm_bundle["model"],
        "class_names": list(svm_bundle["class_names"]),
        "feature_cols": list(svm_bundle["feature_cols"]),
        "has_cnn": False,
        "mobilenet_base": None,
        "mobilenet_head": None,
        "cnn_error": None,
    }

    path_head = model_dir / "mobilenet_head.joblib"
    if path_head.is_file() and (model_dir / "mobilenetv2_base.keras").is_file():
        try:
            head = joblib.load(path_head)
            base = _load_mobilenetv2_compatible(model_dir, cache_dir=cache_dir)
            if base is not None:
                bundle.update({
                    "mobilenet_base": base,
                    "mobilenet_head": (head["l2_norm"], head["scaler_deep"], head["model"]),
                    "has_cnn": True,
                })
        except Exception as exc:
            bundle["cnn_error"] = f"{type(exc).__name__}: {exc}"

    return bundle


def _draw_styled_bbox(
    img_rgb: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    label_text: str,
    color_rgb: tuple[int, int, int],
) -> None:
    cv2.rectangle(img_rgb, (x, y), (x + w, y + h), color_rgb, 3)
    # Corner accent ticks for clean visual polish
    tick = min(14, max(6, min(w, h) // 5))
    cv2.line(img_rgb, (x, y), (x + tick, y), (255, 255, 255), 3)
    cv2.line(img_rgb, (x, y), (x, y + tick), (255, 255, 255), 3)
    cv2.line(img_rgb, (x + w, y + h), (x + w - tick, y + h), (255, 255, 255), 3)
    cv2.line(img_rgb, (x + w, y + h), (x + w, y + h - tick), (255, 255, 255), 3)

    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    ty = max(th + 10, y)
    cv2.rectangle(img_rgb, (x, ty - th - 10), (x + tw + 12, ty), color_rgb, -1)
    cv2.putText(img_rgb, label_text, (x + 6, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)


def run_detection_pipeline(
    bgr: np.ndarray,
    bundle: dict[str, Any],
    primary_model: str = "MobileNetV2",
    min_conf_pct: float = 35.0,
    min_area_ratio: float = 0.008,
    filter_short_straw: bool = True,
    enhance_clear_plastic: bool = True,
    max_objects: int = 6,
    pad_ratio: float = 0.06,
) -> dict[str, Any]:
    """Execute 4-stage coastal waste detection & return visual intermediates + per-object details."""
    t0 = time.time()
    h, w = bgr.shape[:2]
    _, bgr_clean = praproses_citra(bgr)
    if enhance_clear_plastic:
        mask_raw, score_map = segmentasi_hibrid_multi(bgr_clean)
        se_close_val = 13
    else:
        mask_raw, score_map = segmentasi_hibrid_hsv_lab(bgr_clean)
        se_close_val = 9
    edges = deteksi_tepi_canny_auto(bgr_clean)
    _, _, _, clean_mask, valid_objs = sempurnakan_morfologi(
        mask_raw, se_open=5, se_close=se_close_val, min_area_ratio=min_area_ratio
    )

    valid_objs = sorted(valid_objs, key=lambda d: d["area"], reverse=True)
    filtered_objs: list[dict[str, Any]] = []
    for cand in valid_objs:
        cx1, cy1, cx2, cy2 = cand["x"], cand["y"], cand["x"] + cand["w"], cand["y"] + cand["h"]
        cand_box_area = max(1, cand["w"] * cand["h"])
        is_nested = False
        for k in filtered_objs:
            kx1, ky1, kx2, ky2 = k["x"], k["y"], k["x"] + k["w"], k["y"] + k["h"]
            inter = max(0, min(cx2, kx2) - max(cx1, kx1)) * max(0, min(cy2, ky2) - max(cy1, ky1))
            if inter / float(cand_box_area) > 0.30:
                k["mask_comp"] = np.maximum(k["mask_comp"], cand["mask_comp"])
                k["area"] += cand["area"]
                is_nested = True
                break
        if not is_nested:
            filtered_objs.append(cand)
        if len(filtered_objs) >= max_objects:
            break

    use_cnn = bundle.get("has_cnn", False)
    if use_cnn:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    class_names = bundle["class_names"]
    vis_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
    detected_items: list[dict[str, Any]] = []
    skipped_low_conf: list[dict[str, Any]] = []

    lab_clean = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_clean = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2HSV).astype(np.float32)
    b_pad = max(6, min(h, w) // 14)
    bg_lum = float(np.median(np.vstack([
        lab_clean[:b_pad, :, :].reshape(-1, 3),
        lab_clean[-b_pad:, :, :].reshape(-1, 3),
        lab_clean[:, :b_pad, :].reshape(-1, 3),
        lab_clean[:, -b_pad:, :].reshape(-1, 3),
    ])[:, 0]))

    for idx_o, ob in enumerate(filtered_objs, 1):
        comp_bool = ob["mask_comp"] > 0
        comp_mask = comp_bool.astype(np.uint8) * 255
        mean_dl = float(lab_clean[:, :, 0][comp_bool].mean()) - bg_lum
        mean_sat = float(hsv_clean[:, :, 1][comp_bool].mean())
        edge_dens = float((edges[comp_bool] > 0).mean())
        if (mean_dl < -12.0 and mean_sat < 60.0 and edge_dens < 0.065) or (edge_dens < 0.035 and ob["area"] < 0.025 * h * w):
            skipped_low_conf.append({
                "alasan": "Terdeteksi sebagai pasir basah/bayangan gelap bertepi lemah",
                "kelas": "Latar Pantai",
                "conf": 0.0,
            })
            continue

        pad_y, pad_x = int(pad_ratio * h), int(pad_ratio * w)
        y1, y2 = max(0, ob["y"] - pad_y), min(h, ob["y"] + ob["h"] + pad_y)
        x1, x2 = max(0, ob["x"] - pad_x), min(w, ob["x"] + ob["w"] + pad_x)

        # Always compute SVM prediction for live comparison
        vec = ekstrak_fitur_roi(bgr_clean, comp_mask).reshape(1, -1)
        svm_probs = bundle["svm_model"].predict_proba(bundle["scaler_svm"].transform(vec))[0]
        svm_id = int(np.argmax(svm_probs))

        if use_cnn:
            crop_rgb = cv2.resize(
                cv2.cvtColor(bgr_clean[y1:y2, x1:x2], cv2.COLOR_BGR2RGB),
                (224, 224),
                interpolation=cv2.INTER_AREA,
            )
            emb = bundle["mobilenet_base"](
                np.expand_dims(preprocess_input(crop_rgb.astype(np.float32)), 0),
                training=False,
            ).numpy()
            l2_norm, sc_deep, clf_deep = bundle["mobilenet_head"]
            cnn_probs = clf_deep.predict_proba(sc_deep.transform(l2_norm.transform(emb)))[0]
            cnn_id = int(np.argmax(cnn_probs))
        else:
            cnn_probs = svm_probs
            cnn_id = svm_id

        active_probs = cnn_probs if (primary_model == "MobileNetV2" and use_cnn) else svm_probs
        pred_id = int(np.argmax(active_probs))
        pred_lbl = class_names[pred_id]
        conf_pct = float(active_probs[pred_id]) * 100.0
        area_pct = 100.0 * ob["area"] / float(h * w)
        aspect_ratio = max(ob["w"], ob["h"]) / max(1, min(ob["w"], ob["h"]))

        if filter_short_straw and pred_lbl == "07_sedotan_plastik" and aspect_ratio < 2.0:
            skipped_low_conf.append({"alasan": "Rasio aspek < 2.0 untuk sedotan", "kelas": pred_lbl, "conf": conf_pct})
            continue
        if conf_pct < min_conf_pct:
            skipped_low_conf.append({"alasan": f"Confidence < {min_conf_pct:.0f}%", "kelas": pred_lbl, "conf": conf_pct})
            continue

        top3_idx = np.argsort(active_probs)[::-1][:3]
        top3 = [(class_names[i], float(active_probs[i]) * 100.0) for i in top3_idx]
        meta = CLASS_CATALOG.get(pred_lbl, {})
        obj_num = len(detected_items) + 1
        color_rgb = meta.get("warna_rgb", (15, 118, 110))
        short_name = meta.get("nama", pred_lbl)
        _draw_styled_bbox(vis_rgb, ob["x"], ob["y"], ob["w"], ob["h"], f"#{obj_num} {short_name} ({conf_pct:.0f}%)", color_rgb)

        detected_items.append({
            "obj_num": obj_num,
            "kode_kelas": pred_lbl,
            "nama_kelas": short_name,
            "confidence_pct": round(conf_pct, 1),
            "svm_kelas": CLASS_CATALOG.get(class_names[svm_id], {}).get("nama", class_names[svm_id]),
            "svm_conf_pct": round(float(svm_probs[svm_id]) * 100.0, 1),
            "cnn_kelas": CLASS_CATALOG.get(class_names[cnn_id], {}).get("nama", class_names[cnn_id]),
            "cnn_conf_pct": round(float(cnn_probs[cnn_id]) * 100.0, 1),
            "luas_px": ob["area"],
            "tutupan_pct": round(area_pct, 2),
            "aspect_ratio": round(aspect_ratio, 2),
            "bbox": (ob["x"], ob["y"], ob["w"], ob["h"]),
            "crop_rgb": cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB),
            "top3": top3,
            "meta": meta,
        })

    elapsed_ms = (time.time() - t0) * 1000.0
    return {
        "input_rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        "clean_rgb": cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2RGB),
        "score_map": score_map,
        "mask_raw": mask_raw,
        "edges": edges,
        "clean_mask": clean_mask,
        "annotated_rgb": vis_rgb,
        "objects": detected_items,
        "skipped": skipped_low_conf,
        "total_coverage_pct": round(sum(o["tutupan_pct"] for o in detected_items), 2),
        "elapsed_ms": round(elapsed_ms, 0),
        "active_model": "MobileNetV2 + SVM Head" if (primary_model == "MobileNetV2" and use_cnn) else "SVM (71 Ciri PCD)",
    }


def run_whole_roi_pipeline(
    bgr: np.ndarray,
    bundle: dict[str, Any],
    primary_model: str = "MobileNetV2",
) -> dict[str, Any]:
    """Classify whole/primary ROI exactly matching training/testing evaluation (86.88% MobileNetV2)."""
    t0 = time.time()
    bgr_400 = resize_max_dim(bgr, max_dim=400)
    _, clean_400 = praproses_citra(bgr_400)
    mask_raw_400, score_map = segmentasi_hibrid_hsv_lab(clean_400)
    edges = deteksi_tepi_canny_auto(clean_400)
    _, _, _, clean_mask_400, _ = sempurnakan_morfologi(mask_raw_400, se_open=5, se_close=9, min_area_ratio=0.004)

    h, w = clean_400.shape[:2]
    ys, xs = np.where(clean_mask_400 > 0)
    fg_pct = (len(ys) / float(h * w)) if h * w > 0 else 0.0
    if len(ys) > 0 and fg_pct > 0.06:
        pad_y, pad_x = int(0.15 * h), int(0.15 * w)
        y1, y2 = max(0, int(ys.min()) - pad_y), min(h, int(ys.max()) + pad_y)
        x1, x2 = max(0, int(xs.min()) - pad_x), min(w, int(xs.max()) + pad_x)
        crop_bgr = clean_400[y1:y2, x1:x2]
    else:
        y1, y2, x1, x2 = 0, h, 0, w
        crop_bgr = clean_400

    use_cnn = bundle.get("has_cnn", False)
    vec = ekstrak_fitur_roi(clean_400, clean_mask_400).reshape(1, -1)
    svm_probs = bundle["svm_model"].predict_proba(bundle["scaler_svm"].transform(vec))[0]
    svm_id = int(np.argmax(svm_probs))

    if use_cnn:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        rgb_224 = cv2.resize(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
        emb = bundle["mobilenet_base"](
            np.expand_dims(preprocess_input(rgb_224.astype(np.float32)), 0),
            training=False,
        ).numpy()
        l2_norm, sc_deep, clf_deep = bundle["mobilenet_head"]
        cnn_probs = clf_deep.predict_proba(sc_deep.transform(l2_norm.transform(emb)))[0]
        cnn_id = int(np.argmax(cnn_probs))
    else:
        cnn_probs = svm_probs
        cnn_id = svm_id

    active_probs = cnn_probs if (primary_model == "MobileNetV2" and use_cnn) else svm_probs
    class_names = bundle["class_names"]
    pred_id = int(np.argmax(active_probs))
    pred_lbl = class_names[pred_id]
    conf_pct = float(active_probs[pred_id]) * 100.0
    top3_idx = np.argsort(active_probs)[::-1][:3]
    top3 = [(class_names[i], float(active_probs[i]) * 100.0) for i in top3_idx]

    meta = CLASS_CATALOG.get(pred_lbl, {})
    color_rgb = meta.get("warna_rgb", (15, 118, 110))
    short_name = meta.get("nama", pred_lbl)

    vis_rgb = cv2.cvtColor(bgr_400, cv2.COLOR_BGR2RGB).copy()
    _draw_styled_bbox(vis_rgb, x1, y1, max(1, x2 - x1), max(1, y2 - y1), f"{short_name} ({conf_pct:.0f}%)", color_rgb)

    area_px = int((clean_mask_400 > 0).sum())
    cov_pct = round(100.0 * fg_pct, 2)
    obj = {
        "obj_num": 1,
        "kode_kelas": pred_lbl,
        "nama_kelas": short_name,
        "confidence_pct": round(conf_pct, 1),
        "svm_kelas": CLASS_CATALOG.get(class_names[svm_id], {}).get("nama", class_names[svm_id]),
        "svm_conf_pct": round(float(svm_probs[svm_id]) * 100.0, 1),
        "cnn_kelas": CLASS_CATALOG.get(class_names[cnn_id], {}).get("nama", class_names[cnn_id]),
        "cnn_conf_pct": round(float(cnn_probs[cnn_id]) * 100.0, 1),
        "luas_px": area_px,
        "tutupan_pct": cov_pct,
        "aspect_ratio": round(max(x2 - x1, y2 - y1) / max(1, min(x2 - x1, y2 - y1)), 2),
        "bbox": (x1, y1, x2 - x1, y2 - y1),
        "crop_rgb": cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB),
        "top3": top3,
        "meta": meta,
    }
    elapsed_ms = (time.time() - t0) * 1000.0
    return {
        "input_rgb": cv2.cvtColor(bgr_400, cv2.COLOR_BGR2RGB),
        "clean_rgb": cv2.cvtColor(clean_400, cv2.COLOR_BGR2RGB),
        "score_map": score_map,
        "mask_raw": mask_raw_400,
        "edges": edges,
        "clean_mask": clean_mask_400,
        "annotated_rgb": vis_rgb,
        "objects": [obj],
        "skipped": [],
        "total_coverage_pct": cov_pct,
        "elapsed_ms": round(elapsed_ms, 0),
        "active_model": "MobileNetV2 + SVM Head" if (primary_model == "MobileNetV2" and use_cnn) else "SVM (71 Ciri PCD)",
    }


def run_tahap1_noise_benchmark(
    bgr: np.ndarray,
    noise_sigma: float = 18.0,
    clip_limit: float = 2.0,
    bilateral_d: int = 5,
    gauss_k: int = 5,
    median_k: int = 5,
) -> dict[str, Any]:
    """Compute live Stage-1 CLAHE + Denoising visual & PSNR/SSIM comparison."""
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, noise_sigma, bgr.shape).astype(np.float32)
    noisy = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    bgr_gauss = cv2.GaussianBlur(noisy, (gauss_k, gauss_k), 0)
    bgr_med = cv2.medianBlur(noisy, median_k)
    bgr_bil = cv2.bilateralFilter(noisy, d=int(bilateral_d), sigmaColor=75, sigmaSpace=75)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    bgr_clahe = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    ref_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    candidates = [
        ("Baseline Bernoise", noisy),
        (f"Gaussian Blur ({gauss_k}x{gauss_k})", bgr_gauss),
        (f"Median Filter ({median_k}x{median_k})", bgr_med),
        (f"Bilateral Filter (d={bilateral_d})", bgr_bil),
    ]
    rows = []
    imgs = {"Asli (RGB)": ref_rgb, f"CLAHE (clip={clip_limit:.1f})": cv2.cvtColor(bgr_clahe, cv2.COLOR_BGR2RGB)}
    for name, img_cand in candidates:
        rgb_cand = cv2.cvtColor(img_cand, cv2.COLOR_BGR2RGB)
        p_val = float(psnr_metric(ref_rgb, rgb_cand, data_range=255))
        s_val = float(ssim_metric(ref_rgb, rgb_cand, channel_axis=2, data_range=255))
        rows.append({"Metode": name, "PSNR (dB)": round(p_val, 3), "SSIM": round(s_val, 4)})
        imgs[name] = rgb_cand

    return {"metrics_df": pd.DataFrame(rows), "images": imgs}
