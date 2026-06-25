"""
Code under GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007 License
Check out the public Repo
https://github.com/gmiralle/archeology_traceology_WOLF

sur_to_x3p_filter_pipeline.py
==============================
Pipeline de filtrage X3P guidé par la segmentation de surface.
Entrées : fichiers .tiff (segmentation) + fichiers .sur (topographie).
Sorties : fichiers .x3p filtrés par classe de surface.

Deux modes disponibles :

  MODE SAMPLE (--mode sample)
  ───────────────────────────
  Pour chaque paire (.tiff, .sur), applique la segmentation complète et
  produit trois fichiers X3P par échantillon :
      <PREFIX>_polished.x3p
      <PREFIX>_unpolished.x3p
      <PREFIX>_uncertain.x3p

  MODE PATCH (--mode patch)
  ─────────────────────────
  Décompose chaque image en une grille N×N de patches et, pour chaque
  patch qui dépasse les seuils demandés, produit trois fichiers X3P :
      <PREFIX>_r<RR>_c<CC>_polished.x3p
      <PREFIX>_r<RR>_c<CC>_unpolished.x3p
      <PREFIX>_r<RR>_c<CC>_uncertain.x3p
  Les patches qui ne dépassent pas les seuils sont ignorés.

Usage
-----
  python sur_to_x3p_filter_pipeline.py \\
      --tiff_dir  /chemin/vers/tiffs \\
      --sur_dir   /chemin/vers/surs  \\
      --output    /chemin/vers/sortie \\
      --mode      sample              \\   # ou "patch"
      [--grid_n   4]                  \\   # uniquement en mode patch
      [--min_pol  0.20]               \\   # uniquement en mode patch (fraction 0–1)
      [--min_unp  0.20]                   # uniquement en mode patch (fraction 0–1)

Correspondance TIFF ↔ SUR
──────────────────────────
Le script extrait le préfixe numérique à 4 chiffres du nom de chaque
fichier .tiff et cherche un .sur dont le nom contient ce même préfixe.
Par exemple :
    02_predicted_mask.tiff  →  préfixe "0200"  (premiers 4 chiffres trouvés)
    2032_surface.tiff       →  préfixe "2032"
    ...et recherche un .sur dont le nom contient "2032".
Si plusieurs .sur correspondent, le premier par ordre alphabétique est retenu.

Lecture .sur
────────────
Lecteur binaire natif (aucune dépendance externe au-delà de numpy).
Supporte les signatures DIGITAL SURF et DSCOMPRESSED, ainsi que les
types d'objets _SURFACE, _INTENSITYSURFACE, _INTENSITYIMAGE, etc.
"""

# ======================================================================
# 0 — Imports
# ======================================================================
import argparse
import os
import re
import struct
import warnings
import zipfile
import base64
import xml.etree.ElementTree as ET
from pathlib import Path
from itertools import product as iterproduct
import hashlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tifffile
from PIL import Image

from skimage.filters import threshold_otsu, sobel
from skimage.morphology import disk, erosion, dilation, label
from skimage.feature import local_binary_pattern
from skimage.util import img_as_float
from scipy.ndimage import gaussian_filter
from scipy.stats import norm as sp_norm, ks_2samp
from scipy.optimize import minimize_scalar

warnings.filterwarnings("ignore")

# ======================================================================
# PARAMÈTRES GLOBAUX (hérités de surface_segmentation_batch.py)
# ======================================================================
PIXEL_SIZE_UM    = 0.126
MORPH_ERODE_R    = 2
MORPH_DILATE_R   = 2
MIN_AREA_UM2     = 100
LBP_RADIUS       = 3
LBP_N_POINTS     = 24
LBP_VAR_SIGMA    = 2.0
GRAD_VAR_SIGMA   = 3.0
LBP_WEIGHT       = 0.5
GRAD_WEIGHT      = 0.5
UNCERTAIN_MARGIN = 0.03
MIN_COHENS_D     = 0.5
MIN_ROUGH_WEIGHT = 0.05
RESID_KS_ALPHA   = 0.05
Q_SWEEP_MIN      = 0.10
Q_SWEEP_MAX      = 0.80
N_SWEEP          = 300

# ======================================================================
# ── SEGMENTATION (depuis surface_segmentation_batch.py) ──────────────
# ======================================================================

def load_tiff_as_uint8(path: Path) -> np.ndarray:
    """Charge un TIFF et retourne un tableau uint8 2D."""
    with tifffile.TiffFile(path) as tif:
        z = tif.asarray()
    if z.ndim == 2:
        ch0 = z
    elif z.ndim == 3 and z.shape[-1] <= 4:
        ch0 = z[..., 0]
    elif z.ndim == 3:
        ch0 = z[0]
    elif z.ndim == 4:
        ch0 = z[0, 0]
    else:
        raise ValueError(f"Forme inattendue : {z.shape}")
    if ch0.dtype == np.uint8:
        return ch0
    lo, hi = float(ch0.min()), float(ch0.max())
    if hi - lo < 1e-9:
        return np.full(ch0.shape, 128, dtype=np.uint8)
    return ((ch0.astype(np.float64) - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8)


def build_polished_mask(ch0: np.ndarray):
    t_otsu      = threshold_otsu(ch0)
    mask_thresh = ch0 > t_otsu
    mask_eroded = erosion(mask_thresh, disk(MORPH_ERODE_R))
    mask_opened = dilation(mask_eroded, disk(MORPH_DILATE_R))
    min_px      = max(1, int(np.ceil(MIN_AREA_UM2 / PIXEL_SIZE_UM**2)))
    labeled     = label(mask_opened, connectivity=2)
    counts      = np.bincount(labeled.ravel())
    keep_ids    = np.where(counts >= min_px)[0]
    keep_ids    = keep_ids[keep_ids != 0]
    return np.isin(labeled, keep_ids), t_otsu


def build_roughness_map(ch0: np.ndarray):
    mask_empty      = (ch0 == 0)
    intensity_float = img_as_float(ch0)
    lbp_var         = local_binary_pattern(ch0, LBP_N_POINTS, LBP_RADIUS, method="var")
    lbp_smooth      = gaussian_filter(lbp_var, sigma=LBP_VAR_SIGMA)
    lbp_valid       = lbp_smooth[~mask_empty] if mask_empty.any() else lbp_smooth.ravel()
    lbp_min, lbp_max = float(np.nanmin(lbp_valid)), float(np.nanmax(lbp_valid))
    lbp_score       = (lbp_smooth - lbp_min) / (lbp_max - lbp_min + 1e-9)
    sobel_map       = sobel(intensity_float)
    grad_e          = gaussian_filter(sobel_map**2, sigma=GRAD_VAR_SIGMA)
    grad_valid      = grad_e[~mask_empty] if mask_empty.any() else grad_e.ravel()
    ge_min, ge_max  = float(np.nanmin(grad_valid)), float(np.nanmax(grad_valid))
    grad_score      = (grad_e - ge_min) / (ge_max - ge_min + 1e-9)
    roughness       = LBP_WEIGHT * lbp_score + GRAD_WEIGHT * grad_score
    if mask_empty.any():
        roughness[mask_empty] = np.nan
        lbp_score[mask_empty] = np.nan
        grad_score[mask_empty] = np.nan
    return roughness, lbp_score, grad_score, mask_empty


def anchored_analysis(rvals_pol: np.ndarray, rvals_np: np.ndarray):
    mu0  = float(rvals_pol.mean())
    sig0 = max(float(rvals_pol.std()), 1e-4)
    x_min, x_max = float(rvals_np.min()), float(rvals_np.max())
    x_range = x_max - x_min + 1e-9

    def neg_log_lik(w_s, x):
        pdf = w_s * sp_norm.pdf(x, mu0, sig0) + (1.0 - w_s) / x_range
        return -np.log(pdf + 1e-300).sum()

    res      = minimize_scalar(neg_log_lik, bounds=(0.0, 1.0), method="bounded", args=(rvals_np,))
    w_smooth = float(res.x)
    w_rough  = 1.0 - w_smooth

    N_BINS    = 300
    bin_edges = np.linspace(x_min, x_max, N_BINS + 1)
    bin_ctrs  = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_w     = bin_edges[1] - bin_edges[0]
    hist_np, _ = np.histogram(rvals_np, bins=bin_edges, density=False)
    expected_smooth  = w_smooth * sp_norm.pdf(bin_ctrs, mu0, sig0) * bin_w * rvals_np.size
    residual_counts  = hist_np - expected_smooth

    pos_mask = residual_counts > 0
    w_pos    = residual_counts[pos_mask]
    x_pos    = bin_ctrs[pos_mask]
    w_sum    = w_pos.sum() + 1e-12
    mu1      = float((w_pos * x_pos).sum() / w_sum)
    sig1     = max(float(np.sqrt((w_pos * (x_pos - mu1)**2).sum() / w_sum)), 1e-4)

    pooled_sig   = np.sqrt((sig0**2 + sig1**2) / 2)
    cohens_d     = float((mu1 - mu0) / (pooled_sig + 1e-9))
    smooth_px_pdf = w_smooth * sp_norm.pdf(rvals_np, mu0, sig0)
    rough_px_pdf  = w_rough  * sp_norm.pdf(rvals_np, mu1, sig1)
    p_rough_px    = 1.0 - smooth_px_pdf / (smooth_px_pdf + rough_px_pdf + 1e-300)
    p_rough_px    = np.clip(p_rough_px, 0, 1)

    rng          = np.random.default_rng(0)
    n_resid      = max(int(w_rough * rvals_np.size), 10)
    prob_norm    = p_rough_px / (p_rough_px.sum() + 1e-300)
    rough_sample = rng.choice(rvals_np, size=min(20_000, n_resid), replace=True, p=prob_norm)
    synth_sample = rng.normal(mu1, sig1, size=len(rough_sample))
    _, p_ks      = ks_2samp(rough_sample, synth_sample)
    evidence_bimodal = (cohens_d >= MIN_COHENS_D and w_rough >= MIN_ROUGH_WEIGHT and p_ks >= RESID_KS_ALPHA)

    lo, hi  = sorted([mu0, mu1])
    x_scan  = np.linspace(lo, hi, 4000)
    diff    = w_smooth * sp_norm.pdf(x_scan, mu0, sig0) - w_rough * sp_norm.pdf(x_scan, mu1, sig1)
    sign_chg = np.where(np.diff(np.sign(diff)))[0]
    between  = [x_scan[k] for k in sign_chg if lo <= x_scan[k] <= hi]
    gmm_threshold = float(between[0]) if between else float((mu0 + mu1) / 2)

    return dict(mu0=mu0, sig0=sig0, mu1=mu1, sig1=sig1,
                w_smooth=w_smooth, w_rough=w_rough,
                gmm_threshold=gmm_threshold,
                cohens_d=cohens_d, p_ks=p_ks,
                evidence_bimodal=evidence_bimodal)


def sweep_quantile(roughness, mask_polished, mu0, sig0, valid=None):
    if valid is None:
        valid = np.ones(roughness.shape, dtype=bool)
    valid        = valid & ~np.isnan(roughness)
    mask_pol_v   = mask_polished & valid
    mask_non_v   = ~mask_polished & valid
    q_grid       = np.linspace(Q_SWEEP_MIN, Q_SWEEP_MAX, N_SWEEP)
    thresholds   = np.clip(sp_norm.ppf(q_grid, loc=mu0, scale=sig0), 0.0, 1.0)
    score_arr    = np.empty(N_SWEEP)
    total        = valid.sum()
    for i, thr in enumerate(thresholds):
        m_smooth    = (roughness <= thr) & valid
        bp          = (mask_pol_v &  m_smooth).sum()
        io          = (mask_pol_v & ~m_smooth).sum()
        ro          = (mask_non_v &  m_smooth).sum()
        score_arr[i] = bp / (io + ro + 1e-9)
    best_idx = int(np.argmax(score_arr))
    return dict(best_q=float(q_grid[best_idx]),
                best_threshold=float(thresholds[best_idx]),
                best_score=float(score_arr[best_idx]))


def segment_tiff(tiff_path: Path):
    """
    Segmente un TIFF et retourne les trois masques booléens 2D.
    Retourne : (mask_polished, mask_uncertain, mask_unpolished, ch0)
    """
    ch0 = load_tiff_as_uint8(tiff_path)
    mask_polished, _ = build_polished_mask(ch0)
    roughness, _, _, mask_empty = build_roughness_map(ch0)
    valid         = ~mask_empty & ~np.isnan(roughness)
    non_pol_valid = ~mask_polished & valid

    rvals_pol = roughness[mask_polished & valid].astype(np.float64)
    rvals_pol = rvals_pol[~np.isnan(rvals_pol)]
    rvals_np  = roughness[non_pol_valid].astype(np.float64)
    rvals_np  = rvals_np[~np.isnan(rvals_np)]

    if len(rvals_pol) < 10 or len(rvals_np) < 10:
        raise ValueError("Pas assez de pixels valides pour la segmentation.")

    anch     = anchored_analysis(rvals_pol, rvals_np)
    sweep    = sweep_quantile(roughness, mask_polished, anch["mu0"], anch["sig0"], valid)
    best_thr = sweep["best_threshold"]

    strictly_valid      = ~mask_empty
    mask_smooth_r       = roughness <= best_thr
    mask_polished_final = mask_polished & strictly_valid
    mask_uncertain      = non_pol_valid & mask_smooth_r & strictly_valid
    mask_unpolished     = non_pol_valid & ~mask_smooth_r & strictly_valid

    return mask_polished_final, mask_uncertain, mask_unpolished, ch0


# ======================================================================
# ── SUR READER (lecteur binaire natif Digital Surf) ───────────────────
# ======================================================================

def read_sur(path: Path):
    """
    Lit un fichier .sur Digital Surf (MountainsMap).
    Supporte les signatures 'DIGITAL SURF' et 'DSCOMPRESSED'.
    Supporte tous les types d'objets surfaciques (_SURFACE, _INTENSITYSURFACE,
    _INTENSITYIMAGE, etc.) — lecture directe sans rosettasciio.

    Retourne (data_float64, xml_bytes, bin_name, dtype) dans le même format
    qu'attendu par write_x3p / _write_x3p_from_scratch.
    """
    import zlib

    # Facteurs de conversion vers les mètres pour le XML X3P
    _UNIT_TO_M = {
        "m":  1.0,   "mm": 1e-3,  "µm": 1e-6, "um": 1e-6,
        "nm": 1e-9,  "pm": 1e-12, "A":  1e-10, "in": 0.0254,
    }

    with open(path, "rb") as f:

        # ── Entête fixe (longueurs issues de la spécification Digital Surf) ──
        signature   = f.read(12).rstrip(b"\x00").decode("latin-1").strip()
        fmt         = struct.unpack("<h", f.read(2))[0]   # _02_Format
        n_objects   = struct.unpack("<H", f.read(2))[0]   # _03_Number_of_Objects
        version     = struct.unpack("<h", f.read(2))[0]   # _04_Version
        obj_type_id = struct.unpack("<h", f.read(2))[0]   # _05_Object_Type
        f.read(30)                                         # _06_Object_Name
        f.read(30)                                         # _07_Operator_Name
        p_size      = struct.unpack("<h", f.read(2))[0]   # _08_P_Size
        f.read(2)                                          # _09_Acquisition_Type
        f.read(2)                                          # _10_Range_Type
        special_pts = struct.unpack("<h", f.read(2))[0]   # _11_Special_Points
        f.read(2)                                          # _12_Absolute
        f.read(4)                                          # _13_Gauge_Resolution (float)
        w_size      = struct.unpack("<I", f.read(4))[0]   # _14_W_Size
        pt_size_b   = struct.unpack("<h", f.read(2))[0]   # _15_Size_of_Points (bits)
        zmin        = struct.unpack("<i", f.read(4))[0]   # _16_Zmin
        zmax        = struct.unpack("<i", f.read(4))[0]   # _17_Zmax
        n_pts       = struct.unpack("<i", f.read(4))[0]   # _18_Number_of_Points  (colonnes = SizeX)
        n_lines     = struct.unpack("<i", f.read(4))[0]   # _19_Number_of_Lines   (lignes   = SizeY)
        total_pts   = struct.unpack("<i", f.read(4))[0]   # _20_Total_Nb_of_Pts
        x_spacing   = struct.unpack("<f", f.read(4))[0]   # _21_X_Spacing
        y_spacing   = struct.unpack("<f", f.read(4))[0]   # _22_Y_Spacing
        z_spacing   = struct.unpack("<f", f.read(4))[0]   # _23_Z_Spacing
        f.read(16)                                         # _24_Name_of_X_Axis
        f.read(16)                                         # _25_Name_of_Y_Axis
        f.read(16)                                         # _26_Name_of_Z_Axis
        x_step_unit = f.read(16).rstrip(b"\x00").decode("latin-1").strip()  # _27
        y_step_unit = f.read(16).rstrip(b"\x00").decode("latin-1").strip()  # _28
        z_step_unit = f.read(16).rstrip(b"\x00").decode("latin-1").strip()  # _29
        f.read(16)                                         # _30_X_Length_Unit
        f.read(16)                                         # _31_Y_Length_Unit
        f.read(16)                                         # _32_Z_Length_Unit
        x_unit_ratio = struct.unpack("<f", f.read(4))[0]  # _33
        y_unit_ratio = struct.unpack("<f", f.read(4))[0]  # _34
        z_unit_ratio = struct.unpack("<f", f.read(4))[0]  # _35
        f.read(2)                                          # _36_Imprint
        f.read(2)                                          # _37_Inverted
        f.read(2)                                          # _38_Levelled
        f.read(12)                                         # _39_Obsolete
        f.read(2)                                          # _40_Seconds
        f.read(2)                                          # _41_Minutes
        f.read(2)                                          # _42_Hours
        f.read(2)                                          # _43_Day
        f.read(2)                                          # _44_Month
        f.read(2)                                          # _45_Year
        f.read(2)                                          # _46_Day_of_week
        f.read(4)                                          # _47_Measurement_duration (float)
        compressed_size = struct.unpack("<I", f.read(4))[0]  # _48_Compressed_data_size
        f.read(6)                                          # _49_Obsolete
        comment_size = struct.unpack("<h", f.read(2))[0]  # _50_Comment_size
        private_size = struct.unpack("<h", f.read(2))[0]  # _51_Private_size
        f.read(128)                                        # _52_Client_zone
        f.read(4)                                          # _53_X_Offset (float)
        f.read(4)                                          # _54_Y_Offset (float)
        z_offset = struct.unpack("<f", f.read(4))[0]      # _55_Z_Offset
        f.read(4)                                          # _56_T_Spacing (float)
        f.read(4)                                          # _57_T_Offset (float)
        f.read(13)                                         # _58_T_Axis_Name
        f.read(13)                                         # _59_T_Step_Unit

        # Zones variables : commentaire et zone privée
        if comment_size > 0:
            f.read(comment_size)
        if private_size > 0:
            f.read(private_size)

        # ── Lecture des données ──
        psize_bytes = max(int(pt_size_b / 8), 1)
        dtype_int   = np.int16 if psize_bytes == 2 else np.int32

        is_compressed = "DSCOMPRESSED" in signature.upper()

        if is_compressed:
            dir_count = struct.unpack("<I", f.read(4))[0]
            raw_lens, zip_lens = [], []
            for _ in range(dir_count):
                raw_lens.append(struct.unpack("<I", f.read(4))[0])
                zip_lens.append(struct.unpack("<I", f.read(4))[0])
            raw_bytes = b""
            for zl in zip_lens:
                raw_bytes += zlib.decompress(f.read(zl))
            raw_int = np.frombuffer(raw_bytes, dtype=dtype_int)
        else:
            wsize    = max(w_size, 1)
            readsize = total_pts * psize_bytes * wsize
            buf      = f.read(readsize)
            raw_int  = np.frombuffer(buf, dtype=dtype_int)

    # ── Masque des points non mesurés ──
    nm_mask = np.zeros(raw_int.shape, dtype=bool)
    if special_pts == 1:
        nm_mask = raw_int == (zmin - 2)

    # ── Conversion en hauteurs réelles ──
    z_scale = z_spacing / (z_unit_ratio if z_unit_ratio != 0 else 1.0)
    data_f  = (raw_int.astype(np.float64) - zmin) * z_scale + z_offset
    data_f[nm_mask] = np.nan
    data_f = data_f.reshape(n_lines, n_pts)

    # ── Conversion des pas en mètres pour le XML X3P ──
    x_factor = _UNIT_TO_M.get(x_step_unit, 1e-6) / (x_unit_ratio if x_unit_ratio != 0 else 1.0)
    y_factor = _UNIT_TO_M.get(y_step_unit, 1e-6) / (y_unit_ratio if y_unit_ratio != 0 else 1.0)
    step_x_m = abs(x_spacing) * x_factor
    step_y_m = abs(y_spacing) * y_factor

    # Fallback si les pas sont nuls ou aberrants
    if step_x_m <= 0 or not np.isfinite(step_x_m):
        step_x_m = 1e-6
    if step_y_m <= 0 or not np.isfinite(step_y_m):
        step_y_m = 1e-6

    # ── Construction d'un XML compatible avec le X3P fonctionnel MountainsMap ──
    sy_out, sx_out = data_f.shape

    xml_str = f'''<?xml version="1.0" encoding="UTF-8" standalone="no" ?>
    <p:ISO5436_2 xmlns:p="http://www.opengps.eu/2008/ISO5436_2" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.opengps.eu/2008/ISO5436_2 http://www.opengps.eu/2008/ISO5436_2/ISO5436_2.xsd">

    <Record1>
        <Revision>ISO5436 - 2000</Revision>
        <FeatureType>SUR</FeatureType>
        <Axes>
        <CX>
            <AxisType>I</AxisType>
            <DataType>L</DataType>
            <Increment>{step_x_m:.15g}</Increment>
            <Offset>0</Offset>
        </CX>
        <CY>
            <AxisType>I</AxisType>
            <DataType>L</DataType>
            <Increment>{step_y_m:.15g}</Increment>
            <Offset>0</Offset>
        </CY>
        <CZ>
            <AxisType>A</AxisType>
            <DataType>D</DataType>
        </CZ>
        </Axes>
    </Record1>

    <Record2>
        <Date>1970-01-01T01:00:00</Date>
        <Creator/>
        <Instrument>
        <Manufacturer>DIGITAL SURF</Manufacturer>
        <Model>Mountains Map Technology Software</Model>
        <Serial>not available</Serial>
        <Version>11.0</Version>
        </Instrument>
        <CalibrationDate>1970-01-01T01:00:00</CalibrationDate>
        <ProbingSystem>
        <Type>Software</Type>
        <Identification>not available</Identification>
        </ProbingSystem>
        <Comment/>
    </Record2>

    <Record3>
        <MatrixDimension>
        <SizeX>{sx_out}</SizeX>
        <SizeY>{sy_out}</SizeY>
        <SizeZ>1</SizeZ>
        </MatrixDimension>
        <DataLink>
        <PointDataLink>bindata/data.bin</PointDataLink>
        <MD5ChecksumPointData>TO_BE_FILLED</MD5ChecksumPointData>
        </DataLink>
    </Record3>

    <Record4>
        <ChecksumFile>md5checksum.hex</ChecksumFile>
    </Record4>

    </p:ISO5436_2>
    '''

    xml_bytes = xml_str.encode("utf-8")

    # Important : le fichier fonctionnel utilise float64 / DataType D
    return data_f.astype(np.float64), xml_bytes, "bindata/data.bin", np.dtype("<f8")


def write_x3p(data: np.ndarray, xml_data: bytes, bin_name: str,
               dtype: np.dtype, src_path: Path, out_path: Path):
    """
    Écrit un X3P en remplaçant uniquement les données binaires.
    Les valeurs NaN sont préservées comme NaN IEEE 754.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bin_bytes = data.astype(dtype).tobytes()
    with zipfile.ZipFile(src_path, 'r') as src_zf:
        with zipfile.ZipFile(out_path, 'w', zipfile.ZIP_DEFLATED) as out_zf:
            for item in src_zf.infolist():
                if item.filename == bin_name:
                    out_zf.writestr(item, bin_bytes)
                elif item.filename == 'main.xml':
                    out_zf.writestr(item, xml_data)
                else:
                    out_zf.writestr(item, src_zf.read(item.filename))


def apply_boolean_mask_to_x3p(data: np.ndarray, mask_bool: np.ndarray,
                                x3p_shape: tuple) -> np.ndarray:
    """
    Redimensionne mask_bool à la taille du X3P (nearest-neighbor),
    met à NaN tous les pixels hors masque.
    mask_bool : True = conserver, False = NaN
    """
    if mask_bool.shape != x3p_shape:
        img = Image.fromarray(mask_bool.astype(np.uint8) * 255)
        img = img.resize((x3p_shape[1], x3p_shape[0]), Image.NEAREST)
        mask_bool = np.array(img) > 0
    result = data.copy().astype(np.float64)
    result[~mask_bool] = np.nan
    return result


# ======================================================================
# ── CORRESPONDANCE TIFF ↔ SUR ────────────────────────────────────────
# ======================================================================

def extract_prefix(filename: str) -> str:
    """Extrait le premier groupe de ≥4 chiffres consécutifs comme préfixe."""
    digits = re.findall(r'\d+', filename)
    for d in digits:
        if len(d) >= 4:
            return d[:4]
    # fallback : concaténer tous les chiffres jusqu'à 4
    all_digits = ''.join(digits)
    return all_digits[:4].zfill(4) if all_digits else filename[:4]


def match_tiff_to_sur(tiff_files: list, sur_files: list) -> dict:
    """
    Construit un dict  tiff_path → sur_path  en faisant correspondre
    les préfixes numériques.
    """
    sur_index = {}
    for sur in sur_files:
        pfx = extract_prefix(sur.stem)
        sur_index.setdefault(pfx, []).append(sur)

    pairs = {}
    unmatched = []
    for tiff in tiff_files:
        pfx = extract_prefix(tiff.stem)
        candidates = sur_index.get(pfx, [])
        if candidates:
            pairs[tiff] = sorted(candidates)[0]
        else:
            unmatched.append(tiff)

    if unmatched:
        print(f"\n  ⚠  {len(unmatched)} TIFF(s) sans .sur correspondant :")
        for p in unmatched:
            print(f"     {p.name}  (préfixe={extract_prefix(p.stem)})")

    return pairs


# ======================================================================
# ── GRILLE DE PATCHES (depuis patch_decomposition_pipeline.py) ────────
# ======================================================================

def make_grid_slices(H: int, W: int, N: int) -> dict:
    row_edges = np.linspace(0, H, N + 1, dtype=int)
    col_edges = np.linspace(0, W, N + 1, dtype=int)
    slices = {}
    for r in range(N):
        for c in range(N):
            slices[(r, c)] = (
                slice(int(row_edges[r]), int(row_edges[r + 1])),
                slice(int(col_edges[c]), int(col_edges[c + 1])),
            )
    return slices


# ======================================================================
# ── MODE SAMPLE ──────────────────────────────────────────────────────
# ======================================================================

def run_sample_mode(pairs: dict, output_dir: Path):
    """
    Pour chaque paire (tiff, sur), produit trois fichiers X3P :
      <PREFIX>_polished.x3p
      <PREFIX>_unpolished.x3p
      <PREFIX>_uncertain.x3p
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for tiff_path, sur_path in pairs.items():
        prefix = extract_prefix(tiff_path.stem)
        print(f"\n{'='*60}")
        print(f"  Échantillon : {prefix}")
        print(f"  TIFF : {tiff_path.name}")
        print(f"  SUR  : {sur_path.name}")
        print(f"{'='*60}")

        try:
            # 1. Segmentation
            print("  [1/3] Segmentation TIFF ...")
            mask_pol, mask_unc, mask_unp, ch0 = segment_tiff(tiff_path)
            print(f"        poli={mask_pol.mean()*100:.1f}%  "
                  f"incertain={mask_unc.mean()*100:.1f}%  "
                  f"non-poli={mask_unp.mean()*100:.1f}%")

            # 2. Lecture SUR
            print("  [2/3] Lecture SUR ...")
            data, xml_data, bin_name, dtype = read_sur(sur_path)
            x3p_shape = data.shape
            print(f"        forme={x3p_shape}  dtype={dtype}")

            # 3. Écriture des trois fichiers X3P
            print("  [3/3] Écriture des fichiers X3P ...")
            classes = [
                ("polished",   mask_pol),
                ("unpolished", mask_unp),
                ("uncertain",  mask_unc),
            ]
            for label_name, mask_bool in classes:
                filtered = apply_boolean_mask_to_x3p(data, mask_bool, x3p_shape)
                out_name = f"{prefix}_{label_name}.x3p"
                out_path = output_dir / out_name
                _write_x3p_from_scratch(filtered, xml_data, bin_name, dtype, out_path)
                valid_px = int(np.isfinite(filtered).sum())
                print(f"        → {out_name}  ({valid_px:,} points valides)")

            summary.append(dict(prefix=prefix,
                                pol_pct=mask_pol.mean()*100,
                                unc_pct=mask_unc.mean()*100,
                                unp_pct=mask_unp.mean()*100))

        except Exception as exc:
            print(f"  ✗ Erreur pour {prefix}: {exc}")
            import traceback; traceback.print_exc()

    _print_sample_summary(summary)


def _print_sample_summary(summary: list):
    if not summary:
        return
    print(f"\n{'='*60}")
    print("RÉSUMÉ (mode sample)")
    print(f"{'='*60}")
    print(f"{'Préfixe':<10} {'Poli %':>8} {'Incert %':>10} {'Non-poli %':>12}")
    print("-" * 44)
    for r in summary:
        print(f"{r['prefix']:<10} {r['pol_pct']:>8.1f} {r['unc_pct']:>10.1f} {r['unp_pct']:>12.1f}")


# ======================================================================
# ── MODE PATCH ───────────────────────────────────────────────────────
# ======================================================================

def run_patch_mode(pairs: dict, output_dir: Path, grid_n: int,
                   min_pol: float, min_unp: float):
    """
    Pour chaque paire (tiff, sur), décompose en grid_n×grid_n patches.
    Pour chaque patch accepté (selon les seuils), produit trois X3P :
      <PREFIX>_r<RR>_c<CC>_polished.x3p
      <PREFIX>_r<RR>_c<CC>_unpolished.x3p
      <PREFIX>_r<RR>_c<CC>_uncertain.x3p
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_rows = []

    for tiff_path, sur_path in pairs.items():
        prefix = extract_prefix(tiff_path.stem)
        print(f"\n{'='*60}")
        print(f"  Échantillon : {prefix}")
        print(f"  TIFF : {tiff_path.name}")
        print(f"  SUR  : {sur_path.name}")
        print(f"  Grille : {grid_n}×{grid_n}  "
              f"seuils : poli≥{min_pol*100:.0f}%  non-poli≥{min_unp*100:.0f}%")
        print(f"{'='*60}")

        try:
            # 1. Segmentation
            print("  [1/3] Segmentation TIFF ...")
            mask_pol, mask_unc, mask_unp, ch0 = segment_tiff(tiff_path)

            # 2. Lecture SUR
            print("  [2/3] Lecture SUR ...")
            data, xml_data, bin_name, dtype = read_sur(sur_path)
            x3p_shape = data.shape

            # 3. Décomposition en patches et écriture
            print("  [3/3] Décomposition en patches ...")
            H_tiff, W_tiff = mask_pol.shape
            slices_tiff     = make_grid_slices(H_tiff, W_tiff, grid_n)

            H_x3p, W_x3p   = x3p_shape
            slices_x3p      = make_grid_slices(H_x3p, W_x3p, grid_n)

            sample_out = output_dir / prefix
            sample_out.mkdir(parents=True, exist_ok=True)

            accepted = 0
            skipped  = 0

            for (row, col), (rs_t, cs_t) in slices_tiff.items():
                patch_pol  = mask_pol[rs_t, cs_t]
                patch_unc  = mask_unc[rs_t, cs_t]
                patch_unp  = mask_unp[rs_t, cs_t]
                patch_combined = patch_pol | patch_unp | patch_unc

                total_px   = patch_pol.size
                frac_pol   = patch_pol.sum() / total_px
                frac_unp   = patch_unp.sum() / total_px
                frac_unc   = patch_unc.sum() / total_px

                patch_id = f"{prefix}_r{row:02d}_c{col:02d}"

                stats_rows.append(dict(
                    sample=prefix,
                    row=row, col=col,
                    patch_id=patch_id,
                    frac_polished=frac_pol,
                    frac_unpolished=frac_unp,
                    frac_uncertain=frac_unc,
                    accepted=(frac_pol >= min_pol and frac_unp >= min_unp),
                ))

                # Filtre : les deux seuils doivent être atteint
                if frac_pol < min_pol or frac_unp < min_unp:
                    skipped += 1
                    continue

                # Patch X3P : région correspondante
                rs_x, cs_x  = slices_x3p[(row, col)]
                data_patch   = data[rs_x, cs_x].copy()

                for label_name, patch_mask in [
                    ("polished",   patch_pol),
                    ("unpolished", patch_unp),
                    ("uncertain",  patch_unc),
                    ("combined",   patch_combined),
                ]:
                    # Redimensionner le masque du patch TIFF → taille du patch X3P
                    patch_x3p_shape = data_patch.shape
                    filtered_patch  = apply_boolean_mask_to_x3p(
                        data_patch, patch_mask, patch_x3p_shape
                    )
                    out_name = f"{patch_id}_{label_name}.x3p"
                    out_path = sample_out / out_name

                    # Construire un X3P minimal pour le patch
                    # (nouvelle taille SX/SY dans le XML)
                    xml_patch = _update_xml_dimensions(
                        xml_data, patch_x3p_shape[1], patch_x3p_shape[0]
                    )
                    _write_x3p_from_scratch(
                        filtered_patch, xml_patch, bin_name, dtype, out_path
                    )

                accepted += 1

            print(f"        Patches acceptés : {accepted}  "
                  f"ignorés (sous seuil) : {skipped}")

        except Exception as exc:
            print(f"  ✗ Erreur pour {prefix}: {exc}")
            import traceback; traceback.print_exc()

    # Tableau de statistiques
    if stats_rows:
        import csv
        csv_path = output_dir / "patch_statistics.csv"
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=stats_rows[0].keys())
            writer.writeheader()
            writer.writerows(stats_rows)
        print(f"\n  Statistiques patches → {csv_path}")

    _print_patch_summary(stats_rows, grid_n)


def _update_xml_dimensions(xml_data: bytes, new_sx: int, new_sy: int) -> bytes:
    """Met à jour SizeX et SizeY dans le XML pour un patch."""
    xml_str = xml_data.decode('utf-8', errors='replace')
    xml_str = re.sub(r'(<[^>]*:?SizeX[^>]*>)\d+(</[^>]*:?SizeX[^>]*>)',
                     lambda m: f"{m.group(1)}{new_sx}{m.group(2)}", xml_str)
    xml_str = re.sub(r'(<[^>]*:?SizeY[^>]*>)\d+(</[^>]*:?SizeY[^>]*>)',
                     lambda m: f"{m.group(1)}{new_sy}{m.group(2)}", xml_str)
    return xml_str.encode('utf-8')


def _write_x3p_from_scratch(data: np.ndarray, xml_data: bytes,
                            bin_name: str, dtype: np.dtype, out_path: Path):
    """
    Écrit un X3P compatible avec la structure MountainsMap observée :
      - main.xml
      - bindata/data.bin
      - md5checksum.hex

    Les hauteurs sont écrites en float64 little-endian.
    Les NaN sont conservés.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Force le même format que le fichier fonctionnel : float64 little-endian
    bin_name = "bindata/data.bin"
    bin_bytes = np.asarray(data, dtype="<f8").tobytes()

    # MD5 du binaire, à placer dans main.xml
    data_md5 = hashlib.md5(bin_bytes).hexdigest().upper()

    xml_str = xml_data.decode("utf-8", errors="replace")

    # Met à jour le lien binaire
    xml_str = re.sub(
        r"<PointDataLink>.*?</PointDataLink>",
        "<PointDataLink>bindata/data.bin</PointDataLink>",
        xml_str,
        flags=re.DOTALL
    )

    # Met à jour ou insère le checksum des données
    if "<MD5ChecksumPointData>" in xml_str:
        xml_str = re.sub(
            r"<MD5ChecksumPointData>.*?</MD5ChecksumPointData>",
            f"<MD5ChecksumPointData>{data_md5}</MD5ChecksumPointData>",
            xml_str,
            flags=re.DOTALL
        )
    else:
        xml_str = xml_str.replace(
            "</DataLink>",
            f"  <MD5ChecksumPointData>{data_md5}</MD5ChecksumPointData>\n    </DataLink>"
        )

    main_bytes = xml_str.encode("utf-8")

    # md5checksum.hex contient le MD5 de main.xml, comme dans ton fichier fonctionnel
    main_md5 = hashlib.md5(main_bytes).hexdigest()
    checksum_bytes = f"{main_md5} *main.xml\n".encode("ascii")

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bindata/data.bin", bin_bytes)
        zf.writestr("main.xml", main_bytes)
        zf.writestr("md5checksum.hex", checksum_bytes)


def _print_patch_summary(stats_rows: list, grid_n: int):
    if not stats_rows:
        return
    by_sample = {}
    for r in stats_rows:
        by_sample.setdefault(r['sample'], []).append(r)

    print(f"\n{'='*60}")
    print("RÉSUMÉ (mode patch)")
    print(f"{'='*60}")
    print(f"{'Préfixe':<10} {'Patches':>8} {'Acceptés':>10} "
          f"{'Poli moy%':>10} {'Non-poli moy%':>14}")
    print("-" * 56)
    for prefix, rows in by_sample.items():
        accepted = sum(1 for r in rows if r['accepted'])
        pol_moy  = np.mean([r['frac_polished']   for r in rows]) * 100
        unp_moy  = np.mean([r['frac_unpolished'] for r in rows]) * 100
        print(f"{prefix:<10} {len(rows):>8} {accepted:>10} "
              f"{pol_moy:>10.1f} {unp_moy:>14.1f}")


# ======================================================================
# ── MAIN ──────────────────────────────────────────────────────────────
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Filtrage SUR→X3P par segmentation de surface (mode sample ou patch)"
    )
    parser.add_argument("--tiff_dir", required=True,
                        help="Dossier contenant les images .tiff")
    parser.add_argument("--sur_dir",  required=True,
                        help="Dossier contenant les fichiers .sur")
    parser.add_argument("--output",   required=True,
                        help="Dossier de sortie pour les X3P filtrés")
    parser.add_argument("--mode",     choices=["sample", "patch"], default="sample",
                        help="Mode de filtrage : 'sample' ou 'patch'  (défaut: sample)")
    parser.add_argument("--grid_n",   type=int, default=4,
                        help="[mode patch] Nombre de subdivisions par axe (défaut: 4)")
    parser.add_argument("--min_pol",  type=float, default=0.20,
                        help="[mode patch] Fraction minimale de pixels polis pour accepter un patch (défaut: 0.20)")
    parser.add_argument("--min_unp",  type=float, default=0.20,
                        help="[mode patch] Fraction minimale de pixels non-polis pour accepter un patch (défaut: 0.20)")
    args = parser.parse_args()

    tiff_dir = Path(args.tiff_dir)
    sur_dir  = Path(args.sur_dir)
    out_dir  = Path(args.output)

    # Lister les fichiers
    tiff_files = sorted(list(tiff_dir.glob("*.tif")) + list(tiff_dir.glob("*.tiff")))
    sur_files  = sorted(sur_dir.glob("*.sur"))

    if not tiff_files:
        print(f"Aucun .tif/.tiff trouvé dans : {tiff_dir.resolve()}")
        return
    if not sur_files:
        print(f"Aucun .sur trouvé dans : {sur_dir.resolve()}")
        return

    print(f"TIFF trouvés : {len(tiff_files)}")
    print(f"SUR  trouvés : {len(sur_files)}")

    # Appariement
    pairs = match_tiff_to_sur(tiff_files, sur_files)
    if not pairs:
        print("Aucune paire TIFF↔SUR trouvée. Vérifiez les noms de fichiers.")
        return
    print(f"Paires appariées : {len(pairs)}")

    # Exécution
    if args.mode == "sample":
        print(f"\n▶  MODE SAMPLE — sortie : {out_dir.resolve()}")
        run_sample_mode(pairs, out_dir)
    else:
        print(f"\n▶  MODE PATCH — grille {args.grid_n}×{args.grid_n}  "
              f"seuils poli≥{args.min_pol*100:.0f}% / non-poli≥{args.min_unp*100:.0f}%")
        print(f"   Sortie : {out_dir.resolve()}")
        run_patch_mode(pairs, out_dir, args.grid_n, args.min_pol, args.min_unp)

    print(f"\n✅  Terminé. Fichiers enregistrés dans : {out_dir.resolve()}")


if __name__ == "__main__":
    main()