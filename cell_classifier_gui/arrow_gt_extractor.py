"""
arrow_gt_extractor.py
─────────────────────
Extraction des flèches d'annotation ZEN depuis un XLSX (export "Graphics"),
association à la SEGMENTATION RÉELLE des noyaux (détecteur du classifieur),
puis visualisation de vérification sur l'image CZI correspondante.

Principe :
  1. Le xlsx (feuille principale, export ZEN) contient un tableau à la
     ligne 2 dont les en-têtes sont des chemins XML :
       /Elements/Arrow/Attributes/Stroke   -> code couleur ARGB (#FF00FF00…)
       /Elements/Arrow/Geometry/X1,Y1      -> queue de la flèche
       /Elements/Arrow/Geometry/X2,Y2      -> pointe = cellule ciblée
  2. La légende (feuille 2, ici "Feuil2") associe chaque Stroke à un nom
     de couleur français ("Vert", "Bleu", "Rouge", "Jaune") ; les flèches
     rouges n'ont PAS de code ("pas de code" -> Stroke vide/absent).
  3. La cellule ciblée est la POINTE de la flèche (X2, Y2).
  4. Le canal blanc (DAPI) passe dans le détecteur de noyaux du classifieur
     (detect_nuclei : Otsu [+ Otsu local optionnel] + watershed de découpe,
     ou Cellpose si --detection-method) aux MÊMES réglages que la GUI
     (downscale 8192 par défaut). Chaque pointe est ensuite associée au
     noyau segmenté le plus pertinent : noyau contenant la pointe (le plus
     petit en cas d'imbrication), sinon noyau le plus proche sous une
     tolérance ; au-delà -> flèche "non appariée".
  5. Vérification : rendu PNG du CZI (composite fausses couleurs identique
     au classifieur) avec toutes les flèches dessinées + cercle de la
     couleur associée autour du NOYAU APPARIÉ (centre/rayon réels de la
     segmentation), + crops pleine résolution pour contrôle.

Usage :
    python arrow_gt_extractor.py <fichier.xlsx> [--czi image.czi]
        [--out DIR] [--max-dim 4096] [--full-res] [--n-crops 1179]
        [--det-max-dim 8192] [--tol-px 40] [--show-all-nuclei]

Sorties (dans --out, défaut <xlsx_stem>_gt_out à côté du xlsx) :
    <stem>_arrows.csv        flèches + noyau apparié (id, queue, pointe,
                             code, label, centre/aire/rayon du noyau,
                             distance pointe->centre, apparié oui/non)
    <stem>_overlay.png       vue globale downscalée (ou NATIVE avec
                             --full-res) avec flèches + cercles sur noyaux
    crops/crop_XXX.png       crops pleine résolution pour vérification
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import openpyxl
import random

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.cell_classifier_core import (  # noqa: E402
    Config,
    build_composite,
    detect_nuclei,
    find_nearest_nucleus,
    to_uint8,
)


# ─────────────────────────────────────────────────────────────────────────────
#  STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Arrow:
    """Une flèche ZEN : queue (x1,y1) -> pointe/cellule ciblée (x2,y2).

    Coordonnées en pixels NATIFS de l'image CZI.
    """
    arrow_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    stroke: Optional[str]          # '#FF00FF00'… ou None si pas de code
    label: str                     # nom lisible issu de la légende ("Vert"…)

    @property
    def tip(self) -> Tuple[float, float]:
        return (self.x2, self.y2)


@dataclass
class NucleusMatch:
    """Noyau segmenté associé à une flèche (coordonnées natives)."""
    nuc_idx: int                   # index dans la liste des noyaux détectés
    cx: float                      # centre natif
    cy: float
    area: int                      # aire (espace de détection, downscalé)
    r_est: float                   # rayon équivalent NATIF
    dist: float                    # distance pointe -> centre (px natifs)
    inside: bool                   # True si la pointe tombe DANS le noyau


# Noms de couleurs français -> BGR (dessin OpenCV). Tout code hex inconnu
# est converti directement depuis son ARGB.
NAME_TO_BGR: Dict[str, Tuple[int, int, int]] = {
    "vert": (0, 255, 0),
    "bleu": (255, 0, 0),
    "rouge": (0, 0, 255),
    "jaune": (0, 255, 255),
}

COLOR_UNMATCHED = (160, 160, 160)  # gris : flèche sans noyau apparié


def argb_to_bgr(code: str) -> Tuple[int, int, int]:
    """'#AARRGGBB' (ZEN, alpha ignoré) -> tuple BGR."""
    h = code.lstrip("#")
    r, g, b = int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16)
    return (b, g, r)


# ─────────────────────────────────────────────────────────────────────────────
#  LECTURE XLSX
# ─────────────────────────────────────────────────────────────────────────────

def parse_legend(wb: openpyxl.Workbook) -> Dict[str, str]:
    """Lit la feuille de légende : colonne A = code Stroke ('#FF00FF00' ou
    'pas de code'), colonne C = nom de couleur.

    Retourne {code_normalisé: nom}. Les codes manquants sont mappés via la
    clé '' (chaîne vide) — convention 'pas de code' = flèches rouges.
    """
    legend: Dict[str, str] = {}
    for name in wb.sheetnames[1:]:
        ws = wb[name]
        for row in ws.iter_rows(min_row=1, max_row=ws.max_row, max_col=3):
            code, _, color_name = (c.value for c in row)
            if not isinstance(color_name, str):
                continue
            color_name = color_name.strip()
            if not color_name or isinstance(code, str) and code.strip().lower() in ("/elements/arrow/attributes/stroke",):
                continue
            key = "" if (
                code is None or not isinstance(code, str)
                or "pas de code" in code.lower()
            ) else code.strip()
            legend[key] = color_name
            if key == "":
                legend.setdefault("None", color_name)
    return legend


def parse_arrows(xlsx_path: Path, legend: Dict[str, str]) -> List[Arrow]:
    """Extracte toutes les flèches de la feuille principale.

    Les indices de colonnes sont retrouvés via les en-têtes de la ligne 2
    (chemins XML ZEN), pas par position fixe, pour rester robuste à un
    changement d'ordre de colonnes dans un futur export.
    """
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]

    rows_iter = ws.iter_rows(values_only=True)
    col_paths: Optional[Tuple[str, ...]] = None
    for row in rows_iter:
        if any(isinstance(v, str) and v.startswith("/Elements/") for v in row):
            col_paths = row
            break
    if col_paths is None:
        raise ValueError(f"Aucune ligne d'en-têtes '/Elements/…' trouvée dans {xlsx_path}")

    wanted = {
        "id": "/Elements/Arrow/@Id",
        "stroke": "/Elements/Arrow/Attributes/Stroke",
        "x1": "/Elements/Arrow/Geometry/X1",
        "y1": "/Elements/Arrow/Geometry/Y1",
        "x2": "/Elements/Arrow/Geometry/X2",
        "y2": "/Elements/Arrow/Geometry/Y2",
    }
    idx: Dict[str, int] = {}
    for j, path in enumerate(col_paths):
        if isinstance(path, str):
            for key, wpath in wanted.items():
                if path.strip() == wpath:
                    idx[key] = j

    missing = [k for k in wanted if k not in idx]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le xlsx : {missing}")

    arrows: List[Arrow] = []
    for row in rows_iter:
        x1 = row[idx["x1"]]
        if x1 is None:                       # pas une flèche (ligne vide/autre élément)
            continue
        try:
            aid = int(row[idx["id"]])
            x1, y1 = float(x1), float(row[idx["y1"]])
            x2, y2 = float(row[idx["x2"]]), float(row[idx["y2"]])
        except (TypeError, ValueError):
            continue
        raw_stroke = row[idx["stroke"]]
        stroke = raw_stroke.strip() if isinstance(raw_stroke, str) else None
        label = legend.get(stroke or "", legend.get("None", "?"))
        arrows.append(Arrow(aid, x1, y1, x2, y2, stroke, label))
    return arrows


def arrow_bgr(arrow: Arrow) -> Tuple[int, int, int]:
    """Couleur BGR de dessin pour une flèche."""
    if arrow.stroke:
        return argb_to_bgr(arrow.stroke)
    name = arrow.label.lower()
    if name in NAME_TO_BGR:
        return NAME_TO_BGR[name]
    return (255, 255, 255)  # fallback blanc si vraiment inconnu


# ─────────────────────────────────────────────────────────────────────────────
#  IMAGE CZI
# ─────────────────────────────────────────────────────────────────────────────

def load_raw(czi_path: Path) -> np.ndarray:
    """Charge le CZI et retourne le tableau squeeze (C, Y, X) uint16."""
    from czifile import imread
    print(f"Lecture CZI : {czi_path} (peut prendre quelques secondes…)")
    data = np.squeeze(imread(str(czi_path)))
    if data.ndim != 3:
        raise ValueError(f"Shape CZI inattendue après squeeze : {data.shape}")
    return data


def composite_from_raw(
    data: np.ndarray,
    channels: Tuple[int, int, int, int],
    max_dim: Optional[int],
) -> Tuple[np.ndarray, float]:
    """Composite fausses couleurs (BGR uint8) identique à celui du
    classifieur, downscalé à max_dim (None = résolution native).

    Retourne (composite, scale) avec scale = taille_sortie / taille_native.

    NB mémoire : le CZI natif fait ~3 Go en uint16 ; canaux traités UN PAR
    UN pour ne jamais materialiser les 4 canaux flottants simultanément.
    """
    H, W = data.shape[1], data.shape[2]
    s = min(1.0, max_dim / max(H, W)) if max_dim else 1.0
    out_size = (max(1, int(W * s)), max(1, int(H * s)))

    smalls: List[np.ndarray] = []
    for c in channels:
        ch = data[c].astype(np.float32)
        small = cv2.resize(ch, out_size, interpolation=cv2.INTER_AREA)
        smalls.append(to_uint8(small, max_dim=None))
        del ch, small

    composite = build_composite(smalls[1], smalls[2], smalls[3], smalls[0])
    return composite, out_size[0] / W


def detect_nuclei_from_raw(
    data: np.ndarray,
    ch_white: int,
    cfg: Config,
    det_max_dim: Optional[int],
) -> Tuple[List[Tuple[int, int, int, int]], float]:
    """Détecte les noyaux sur le canal blanc via le détecteur du classifieur.

    La détection tourne sur l'image downscalée à det_max_dim (même
    convention que la GUI : les seuils/aires de Config sont calibrés dans
    cet espace). Retourne :
        nuclei     – liste (cx, cy, area, r_est) en coordonnées DE DÉTECTION
        scale_det  – facteur espace détection -> natif (multiplier par lui)
    """
    print(f"Détection des noyaux (méthode '{cfg.detection_method}', "
          f"downscale {det_max_dim})…")
    white_u8 = to_uint8(
        data[ch_white],
        max_dim=det_max_dim,
        clip_low=cfg.white_clip_low,
        clip_high=cfg.white_clip_high,
        gamma=cfg.white_gamma,
    )
    nuclei, n_ws_split, _blobs, median_single = detect_nuclei(white_u8, cfg)
    H, W = white_u8.shape
    scale_det = data.shape[2] / W          # px détection -> px natifs
    print(f"{len(nuclei)} noyaux détectés "
          f"(médiane noyau isolé : {median_single:.0f} px², "
          f"{n_ws_split} blobs découpés par watershed)")
    return nuclei, scale_det


# ─────────────────────────────────────────────────────────────────────────────
#  ASSOCIATION FLÈCHE -> NOYAU
# ─────────────────────────────────────────────────────────────────────────────

def associate_arrows_to_nuclei(
    arrows: List[Arrow],
    nuclei: List[Tuple[int, int, int, int]],
    scale_det: float,
    tol_px: float = 40.0,
) -> Dict[int, NucleusMatch]:
    """Associe chaque flèche au noyau segmenté le plus pertinent.

    Réutilise find_nearest_nucleus du classifieur (même sémantique que le
    clic GUI) : priorité aux noyaux CONTENANT la pointe — le plus petit en
    cas d'imbrication — sinon noyau le plus proche sous tolérance tol_px
    (px natifs). Au-delà : pas d'appariement (flèche signalée dans le CSV).

    `nuclei` est en coordonnées de détection ; les résultats sont convertis
    en coordonnées natives (aire conservée telle quelle, espace dét.).

    Convention : scale_det = px NATIFS par px de détection (>1 si l'image
    de détection est downscalée). Natif -> dét. : DIVISER ; dét. -> natif :
    MULTIPLIER.
    """
    results_like = [(cx, cy, False, False, False, r_est)
                    for cx, cy, _a, r_est in nuclei]
    tol_det = tol_px / scale_det

    matches: Dict[int, NucleusMatch] = {}
    for a in arrows:
        tx, ty = a.x2 / scale_det, a.y2 / scale_det   # pointe en espace dét.
        i = find_nearest_nucleus(results_like, tx, ty, max_dist=tol_det)
        if i is None:
            continue
        cx, cy, _g, _r, _b, r_est = results_like[i]
        dist = math.hypot(tx - cx, ty - cy) * scale_det       # px natifs
        r_nat = r_est * scale_det
        matches[a.arrow_id] = NucleusMatch(
            nuc_idx=i,
            cx=cx * scale_det, cy=cy * scale_det,
            area=nuclei[i][2],
            r_est=r_nat,
            dist=dist,
            inside=(dist <= r_nat),
        )
    return matches


# ─────────────────────────────────────────────────────────────────────────────
#  DESSIN
# ─────────────────────────────────────────────────────────────────────────────

TIP_RADIUS_PX = 35.0     # rayon (px natifs) si AUCUN noyau apparié (repli)


def draw_gt(
    canvas: np.ndarray,
    arrows: List[Arrow],
    matches: Dict[int, NucleusMatch],
    scale: float,
    nuclei_det: Optional[List[Tuple[int, int, int, int]]] = None,
    show_all_nuclei: bool = False,
) -> None:
    """Dessine les noyaux (optionnel, discret), les cercles d'appariement et
    les flèches.

    - noyau apparié  : cercle de la couleur de la flèche centré sur le
                       CENTRE réel de la segmentation, rayon = r_est réel ;
    - sans appariement : petit cercle gris sur la pointe (zone de repli).
    """
    th = max(1, int(round(3.0 * scale)))
    if show_all_nuclei and nuclei_det:
        gth = max(1, int(round(1.0 / scale)))      # épaisseur ~1 px écran
        for cx, cy, _a, r_est in nuclei_det:
            cv2.circle(canvas,
                       (int(cx * scale), int(cy * scale)),
                       max(1, int(round(r_est * scale))),
                       (95, 95, 95), gth, cv2.LINE_AA)

    for a in arrows:
        color = arrow_bgr(a)
        p1 = (int(a.x1 * scale), int(a.y1 * scale))
        p2 = (int(a.x2 * scale), int(a.y2 * scale))
        cv2.arrowedLine(canvas, p1, p2, color, th, cv2.LINE_AA, tipLength=0.35)

        m = matches.get(a.arrow_id)
        if m is not None:
            center = (int(round(m.cx * scale)), int(round(m.cy * scale)))
            radius = max(3, int(round((m.r_est + 4.0) * scale)))
            cv2.circle(canvas, center, radius, color, th, cv2.LINE_AA)
        else:
            cv2.circle(canvas, p2, max(3, int(round(TIP_RADIUS_PX * scale))),
                       COLOR_UNMATCHED, th, cv2.LINE_AA)


def add_legend_gt(canvas: np.ndarray, arrows: List[Arrow],
                  matches: Dict[int, NucleusMatch]) -> None:
    """Légende : un compte par label de flèche + score d'appariement."""
    counts: Dict[str, Tuple[Tuple[int, int, int], int]] = {}
    for a in arrows:
        col, n = counts.get(a.label, (arrow_bgr(a), 0))
        counts[a.label] = (col, n + 1)
    x0, y0, lh, sq = 12, 22, 24, 14
    for label, (col, n) in sorted(counts.items()):
        n_ok = sum(1 for a in arrows if a.label == label and a.arrow_id in matches)
        cv2.rectangle(canvas, (x0, y0 - sq + 4), (x0 + sq, y0 + 4), col, -1)
        cv2.putText(canvas, f"Fleche {label} ({n}, noyaux {n_ok})",
                    (x0 + sq + 6, y0 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        y0 += lh


def save_verification_crops(
    out_dir: Path,
    data: np.ndarray,
    channels: Tuple[int, int, int, int],
    arrows: List[Arrow],
    matches: Dict[int, NucleusMatch],
    n_crops: int,
    crop_half: int = 220,
    nuclei_det: Optional[List[Tuple[int, int, int, int]]] = None,
    scale_det: float = 1.0,
) -> List[Path]:
    """Crops PLEINE RÉSOLUTION autour des cellules ciblées (toutes les
    classes représentées) — vérification visuelle complète de l'algo :

      - tous les noyaux DÉTECTÉS présents dans le crop : cercle gris fin
        (centre/rayon réels de la segmentation) ;
      - noyau APPARIÉ : cercle épais de la couleur de la flèche ;
      - flèche ZEN d'origine ;
      - texte : id, label, distance pointe->centre, rayon du noyau.

    Retourne la liste des fichiers écrits.
    """
    rng = np.random.default_rng(42)
    picked: List[Arrow] = []
    for label in sorted({a.label for a in arrows}):
        pool = [a for a in arrows if a.label == label]
        k = max(1, round(n_crops * len(pool) / len(arrows)))
        k = min(k, len(pool))
        picked.extend(rng.choice(pool, size=k, replace=False))

    H, W = data.shape[1], data.shape[2]

    # Bornes de normalisation globales (percentiles sur un sous-échantillon
    # 1 pixel sur 16) : permet de normaliser chaque crop indépendamment sans
    # jamais materialiser les canaux uint8/float PLEIN FORMAT (~Go).
    bounds: List[Tuple[float, float]] = []
    for c in range(data.shape[0]):
        sub = data[c].ravel()[::16].astype(np.float32)
        lo, hi = np.percentile(sub, [0.5, 99.5])
        bounds.append((float(lo), max(float(hi), float(lo) + 1e-6)))

    def _crop_composite(cx0: int, cy0: int, cx1: int, cy1: int) -> np.ndarray:
        chs = []
        for c in channels:
            a = data[c][cy0:cy1, cx0:cx1].astype(np.float32)
            lo, hi = bounds[c]
            a = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
            chs.append((a * 255).astype(np.uint8))
        return build_composite(chs[1], chs[2], chs[3], chs[0])

    crops_dir = out_dir / "crops"
    if crops_dir.exists():
        for old in crops_dir.glob("*.png"):
            old.unlink()
    else:
        crops_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for i, a in enumerate(picked):
        m = matches.get(a.arrow_id)
        # centre du crop : noyau apparié sinon pointe
        fcx, fcy = (m.cx, m.cy) if m is not None else (a.x2, a.y2)
        cx, cy = int(round(fcx)), int(round(fcy))
        x0, x1 = max(0, cx - crop_half), min(W, cx + crop_half)
        y0, y1 = max(0, cy - crop_half), min(H, cy + crop_half)
        crop = _crop_composite(x0, y0, x1, y1)
        ox, oy = x0, y0                      # offset crop -> global

        # 1. Tous les noyaux détectés visibles dans le crop (gris fin)
        if nuclei_det:
            for ncx, ncy, _na, nr in nuclei_det:
                gx, gy = ncx * scale_det, ncy * scale_det
                if x0 - 60 <= gx <= x1 + 60 and y0 - 60 <= gy <= y1 + 60:
                    cv2.circle(crop,
                               (int(round(gx - ox)), int(round(gy - oy))),
                               max(3, int(round(nr * scale_det))),
                               (200, 200, 200), 1, cv2.LINE_AA)

        color = arrow_bgr(a) if m is not None else COLOR_UNMATCHED
        # 2. Flèche ZEN d'origine
        cv2.arrowedLine(crop,
                        (int(a.x1 - ox), int(a.y1 - oy)),
                        (int(a.x2 - ox), int(a.y2 - oy)),
                        color, 2, cv2.LINE_AA, tipLength=0.3)
        # 3. Noyau apparié surligné (centre/rayon réels) ou repli pointe
        lines: List[str] = []
        if m is not None:
            ccx, ccy = int(round(m.cx - ox)), int(round(m.cy - oy))
            rr = max(6, int(round(m.r_est + 4.0)))
            cv2.circle(crop, (ccx, ccy), rr, color, 2, cv2.LINE_AA)
            tag = "dans noyau" if m.inside else "hors noyau"
            lines.append(f"id={a.arrow_id} {a.label} d={m.dist:.0f}px ({tag})")
            lines.append(f"noyau r={m.r_est:.0f}px aire={m.area}px2")
        else:
            cv2.circle(crop, (int(a.x2 - ox), int(a.y2 - oy)),
                       35, COLOR_UNMATCHED, 2, cv2.LINE_AA)
            lines.append(f"id={a.arrow_id} {a.label} SANS NOYAU (<{35:.0f}px)")
        for k, txt in enumerate(lines):
            cv2.putText(crop, txt, (8, 20 + 18 * k),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        tag = "ok" if m is not None else "sans"
        f = crops_dir / f"crop_{i:03d}_id{a.arrow_id}_{a.label.lower()}_{tag}.png"
        cv2.imwrite(str(f), crop)
        written.append(f)

    return written


# ─────────────────────────────────────────────────────────────────────────────
#  EXPORT CSV
# ─────────────────────────────────────────────────────────────────────────────

def export_arrows_csv(csv_path: Path, arrows: List[Arrow],
                      matches: Dict[int, NucleusMatch]) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arrow_id", "tail_x", "tail_y", "tip_x", "tip_y",
                    "stroke_code", "label",
                    "matched", "nuc_idx", "nuc_cx", "nuc_cy", "nuc_area",
                    "nuc_r_est", "dist_tip_center_px", "tip_inside_nucleus"])
        for a in arrows:
            m = matches.get(a.arrow_id)
            if m is not None:
                w.writerow([a.arrow_id, f"{a.x1:.2f}", f"{a.y1:.2f}",
                            f"{a.x2:.2f}", f"{a.y2:.2f}",
                            a.stroke or "", a.label,
                            1, m.nuc_idx, f"{m.cx:.1f}", f"{m.cy:.1f}",
                            m.area, f"{m.r_est:.1f}",
                            f"{m.dist:.1f}", int(m.inside)])
            else:
                w.writerow([a.arrow_id, f"{a.x1:.2f}", f"{a.y1:.2f}",
                            f"{a.x2:.2f}", f"{a.y2:.2f}",
                            a.stroke or "", a.label,
                            0, "", "", "", "", "", "", ""])


# ─────────────────────────────────────────────────────────────────────────────
#  BASE DE DONNÉES D'ENTRAÎNEMENT (un dossier par couleur)
# ─────────────────────────────────────────────────────────────────────────────

def extract_dataset(
    out_dir: Path,
    data: np.ndarray,
    channels: Tuple[int, int, int, int],
    arrows: List[Arrow],
    matches: Dict[int, NucleusMatch],
    patch_size: int = 128,
    save_channels: bool = False,
    nuclei_det: Optional[List[Tuple[int, int, int, int]]] = None,
    scale_det: float = 1.0,
    negatives: int = 0,
) -> Optional[Path]:
    """Construit la base de données pour un futur classifieur :

        db/<Couleur>/cell_<arrow_id>.png      patch composite centré sur le
                                              NOYAU APPARIÉ (taille fixe)
        db/<Couleur>/cell_<arrow_id>_tip.png  flèches SANS noyau détecté :
                                              patch centré sur la POINTE
        db/Negatif/cell_neg_<n>.png           (si negatives>0) patches des
                                              noyaux DÉTECTÉS NON appariés à
                                              une flèche GT -> classe négative
        db_manifest.csv                       métadonnées de chaque patch

    Toutes les flèches sont incluses dans le dossier de leur couleur ;
    celles sans noyau apparié sont centrées sur les coordonnées ciblées
    par la pointe et marquées matched=0 dans le manifeste.

    Négatifs : tirés aléatoirement mais STRATIFIÉS SPATIALEMENT (grille
    6x6 sur la lame) pour éviter un biais de position ; manifeste avec
    label=Negatif, matched=1 et nuc_r_est natif du noyau détecté. Une
    planche db_neg_preview.png (48 premiers patches) permet la vérification
    manuelle recommandée avant entraînement.

    Retourne le chemin du dossier db.
    """
    H, W = data.shape[1], data.shape[2]
    half = patch_size // 2

    # Bornes de normalisation globales par canal (percentiles sous-échantillonnés)
    bounds: List[Tuple[float, float]] = []
    for c in range(data.shape[0]):
        sub = data[c].ravel()[::16].astype(np.float32)
        lo, hi = np.percentile(sub, [0.5, 99.5])
        bounds.append((float(lo), max(float(hi), float(lo) + 1e-6)))

    def _patch(cx: int, cy: int) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Patch composite (taille fixe, padding noir aux bords) + canaux bruts."""
        x0, x1 = cx - half, cx - half + patch_size
        y0, y1 = cy - half, cy - half + patch_size
        gx0, gy0 = max(0, x0), max(0, y0)
        gx1, gy1 = min(W, x1), min(H, y1)
        chs_u8: List[np.ndarray] = []
        for c in range(data.shape[0]):
            a = np.zeros((patch_size, patch_size), dtype=np.float32)
            if gx1 > gx0 and gy1 > gy0:
                sub_a = data[c][gy0:gy1, gx0:gx1].astype(np.float32)
                lo, hi = bounds[c]
                a[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = np.clip(
                    (sub_a - lo) / (hi - lo), 0.0, 1.0)
            chs_u8.append((a * 255).astype(np.uint8))
        comp = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
        comp[:, :, 0] = chs_u8[3]                       # bleu
        comp[:, :, 1] = chs_u8[1]                       # vert
        comp[:, :, 2] = chs_u8[2]                       # rouge
        w_contrib = (chs_u8[0] * 0.4).astype(np.uint8)  # blanc DAPI
        comp = np.clip(comp.astype(np.int16) + w_contrib[:, :, None],
                       0, 255).astype(np.uint8)
        return comp, chs_u8

    db_dir = out_dir / "db"
    db_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[List] = []
    counts_out: Dict[str, int] = {}
    counts_tip: Dict[str, int] = {}

    for a in arrows:
        m = matches.get(a.arrow_id)
        label_dir = db_dir / a.label
        label_dir.mkdir(exist_ok=True)

        if m is not None:
            cx, cy = int(round(m.cx)), int(round(m.cy))
            suffix = ""
        else:
            cx, cy = int(round(a.x2)), int(round(a.y2))
            suffix = "_tip"
        comp, chs_u8 = _patch(cx, cy)

        base = f"cell_{a.arrow_id:05d}{suffix}"
        f_rel = str(Path(a.label) / f"{base}.png")
        cv2.imwrite(str(db_dir / f_rel), comp)
        if save_channels:
            for c in range(len(chs_u8)):
                cv2.imwrite(str(db_dir / Path(a.label) / f"{base}_c{c}.png"),
                            chs_u8[c])

        counts_out[a.label] = counts_out.get(a.label, 0) + 1
        if m is not None:
            manifest_rows.append([
                f_rel, a.label, a.arrow_id, 1, m.nuc_idx,
                f"{m.cx:.1f}", f"{m.cy:.1f}", f"{m.r_est:.1f}", m.area,
                f"{m.dist:.1f}", int(m.inside),
            ])
        else:
            counts_tip[a.label] = counts_tip.get(a.label, 0) + 1
            manifest_rows.append([
                f_rel, a.label, a.arrow_id, 0, "",
                f"{a.x2:.1f}", f"{a.y2:.1f}", "", "", "", "",
            ])

    # ── Classe négative : noyaux détectés NON appariés à une flèche ──────
    neg_rows: List[List] = []
    if negatives > 0:
        if not nuclei_det:
            print("!! --negatives demandé mais aucune détection disponible.")
        else:
            matched_idx = {m.nuc_idx for m in matches.values()}
            Hn, Wn = data.shape[1], data.shape[2]
            rng = random.Random(42)
            grid = 6   # stratification spatiale 6x6
            cells: Dict[Tuple[int, int], List[int]] = {}
            for idx, (ncx, ncy, _na, nr) in enumerate(nuclei_det):
                if idx in matched_idx or idx < 0:
                    continue
                gx = min(grid - 1, int(ncx * scale_det / Wn * grid))
                gy = min(grid - 1, int(ncy * scale_det / Hn * grid))
                cells.setdefault((gy, gx), []).append(idx)
            for v in cells.values():
                rng.shuffle(v)

            neg_dir = db_dir / "Negatif"
            neg_dir.mkdir(exist_ok=True)
            picked: List[int] = []
            keys = list(cells.keys())
            while len(picked) < negatives and any(cells[k] for k in keys):
                for k in keys:
                    if len(picked) >= negatives:
                        break
                    if cells[k]:
                        picked.append(cells[k].pop())
            preview: List[np.ndarray] = []
            for n_i, det_idx in enumerate(picked):
                ncx, ncy, na, nr = nuclei_det[det_idx]
                cx, cy = int(round(ncx * scale_det)), int(round(ncy * scale_det))
                r_nat = nr * scale_det
                comp, chs_u8 = _patch(cx, cy)
                base = f"cell_neg_{n_i:05d}"
                f_rel = str(Path("Negatif") / f"{base}.png")
                cv2.imwrite(str(db_dir / f_rel), comp)
                if save_channels:
                    for c in range(len(chs_u8)):
                        cv2.imwrite(str(db_dir / "Negatif" / f"{base}_c{c}.png"),
                                    chs_u8[c])
                neg_rows.append([
                    f_rel, "Negatif", f"neg{n_i:05d}", 1, det_idx,
                    f"{float(cx):.1f}", f"{float(cy):.1f}", f"{r_nat:.1f}",
                    na, "", "",
                ])
                if len(preview) < 48:
                    preview.append(comp)
            counts_out["Negatif"] = len(neg_rows)

            # Planche de vérification manuelle (48 premiers négatifs)
            if preview:
                cols_p, rows_p = 8, (len(preview) + 7) // 8
                sheet = np.zeros((rows_p * patch_size,
                                  cols_p * patch_size, 3), np.uint8)
                for i, im in enumerate(preview):
                    ry, cx_ = divmod(i, cols_p)
                    sheet[ry * patch_size:(ry + 1) * patch_size,
                          cx_ * patch_size:(cx_ + 1) * patch_size] = im
                prev_path = db_dir / "db_neg_preview.png"
                cv2.imwrite(str(prev_path), sheet)
                print(f"Planche de vérification des négatifs -> {prev_path} "
                      "(à inspecter : faux négatifs d'annotation possibles)")

    manifest_path = out_dir / "db_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "arrow_id", "matched", "nuc_idx",
                    "center_cx", "center_cy", "nuc_r_est", "nuc_area",
                    "dist_tip_center_px", "tip_inside_nucleus"])
        w.writerows(manifest_rows)
        w.writerows(neg_rows)

    print(f"\nBase d'entraînement -> {db_dir}")
    for label in sorted(counts_out):
        tip_n = counts_tip.get(label, 0) if label != "Negatif" else 0
        extra = f" (dont {tip_n} centrées pointe, sans noyau)" if tip_n else ""
        n_lab = counts_out[label]
        print(f"  {label:<6} : {n_lab} patches "
              f"({patch_size}x{patch_size}){extra}")
    print(f"  total  : {sum(counts_out.values())} patches")
    print(f"Manifeste -> {manifest_path}")
    return db_dir


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def find_default_czi(xlsx_path: Path) -> Optional[Path]:
    """Cherche le CZI correspondant : '<stem>Original.czi' puis '<stem>.czi'
    puis tout '*.czi' du dossier du xlsx."""
    stem = xlsx_path.stem
    for cand in (xlsx_path.with_name(f"{stem}Original.czi"),
                 xlsx_path.with_name(f"{stem}.czi")):
        if cand.exists():
            return cand
    siblings = sorted(xlsx_path.parent.glob("*.czi"))
    return siblings[0] if siblings else None


def print_match_report(arrows: List[Arrow], matches: Dict[int, NucleusMatch]) -> None:
    """Résumé console de l'appariement."""
    n = len(arrows)
    n_m = len(matches)
    print(f"\n=== Appariement flèches -> noyaux : {n_m}/{n} "
          f"({100.0 * n_m / max(n, 1):.1f} %) ===")
    for label in sorted({a.label for a in arrows}):
        pool = [a for a in arrows if a.label == label]
        ok = sum(1 for a in pool if a.arrow_id in matches)
        inside = sum(1 for a in pool
                     if a.arrow_id in matches and matches[a.arrow_id].inside)
        print(f"  {label:<6} : {ok}/{len(pool)} appariées "
              f"(pointe dans le noyau : {inside})")
    dists = sorted(m.dist for m in matches.values())
    if dists:
        mid = len(dists) // 2
        med = dists[mid] if len(dists) % 2 else 0.5 * (dists[mid - 1] + dists[mid])
        print(f"  distance pointe->centre : médiane {med:.0f} px, "
              f"max {dists[-1]:.0f} px")
    unmatched = [a.arrow_id for a in arrows if a.arrow_id not in matches]
    if unmatched:
        shown = ", ".join(map(str, unmatched[:15]))
        more = f" …(+{len(unmatched) - 15})" if len(unmatched) > 15 else ""
        print(f"  SANS noyau (ids) : {shown}{more}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Flèches GT ZEN -> noyaux détectés + overlay PNG")
    p.add_argument("xlsx_path", help="XLSX d'annotations ZEN (flèches)")
    p.add_argument("--czi", default=None,
                   help="CZI correspondant (défaut : sibling <stem>Original.czi)")
    p.add_argument("--out", default=None,
                   help="Dossier de sortie (défaut : <xlsx_stem>_gt_out)")
    p.add_argument("--max-dim", type=int, default=4096,
                   help="Dimension max de l'overlay global (défaut 4096)")
    p.add_argument("--full-res", action="store_true",
                   help="Overlay à la résolution NATIVE du CZI (gros PNG, "
                        "écriture plus longue)")
    p.add_argument("--n-crops", type=int, default=12,
                   help="Nombre de crops pleine résolution pour vérification")
    p.add_argument("--no-crops", action="store_true",
                   help="Ne pas générer les crops de vérification")
    p.add_argument("--crops-only", action="store_true",
                   help="Ne génère QUE les crops (pas d'overlay, CSV réécrit)")
    p.add_argument("--det-max-dim", type=int, default=8192,
                   help="Downscale pour la DÉTECTION des noyaux (comme la "
                        "GUI, défaut 8192)")
    p.add_argument("--detection-method", choices=["watershed", "cellpose"],
                   default=None,
                   help="Méthode de détection (défaut : celle du Config)")
    p.add_argument("--min-circularity", type=float, default=0.0,
                   help="Filtrage circularite (0=desactive)")
    p.add_argument("--tol-px", type=float, default=40.0,
                   help="Distance max pointe->centre (px natifs) pour "
                        "appariement (défaut 40)")
    p.add_argument("--show-all-nuclei", action="store_true",
                   help="Trace aussi TOUS les noyaux détectés (cercles gris fins)")
    p.add_argument("--make-db", action="store_true",
                   help="Construit la base d'entraînement : un dossier par "
                        "couleur, un patch image par noyau ciblé")
    p.add_argument("--negatives", type=int, default=0,
                   help="Avec --make-db : exporte aussi N patches NÉGATIFS "
                        "(noyaux détectés non appariés à une flèche GT), "
                        "tirés avec stratification spatiale 6x6 -> db/Negatif/ "
                        "(recommandé : 300-600 ; planche de vérification "
                        "db_neg_preview.png générée)")
    p.add_argument("--patch-size", type=int, default=128,
                   help="Taille des patches de la base (défaut 128 px natifs)")
    p.add_argument("--save-channels", action="store_true",
                   help="Avec --make-db : sauvegarde aussi les 4 canaux "
                        "bruts de chaque patch (<base>_c0..c3.png)")
    args = p.parse_args(argv)

    xlsx_path = Path(args.xlsx_path).resolve()
    if not xlsx_path.exists():
        print(f"Introuvable : {xlsx_path}")
        return 2
    czi_path = Path(args.czi).resolve() if args.czi else find_default_czi(xlsx_path)
    out_dir = Path(args.out) if args.out else xlsx_path.with_name(f"{xlsx_path.stem}_gt_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1-2. XLSX -> légende + flèches
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    legend = parse_legend(wb)
    print("Légende :", legend or "(aucune feuille de légende exploitable)")
    arrows = parse_arrows(xlsx_path, legend)
    if not arrows:
        print("Aucune flèche extraite.")
        return 1

    counts: Dict[str, int] = {}
    for a in arrows:
        counts[a.label] = counts.get(a.label, 0) + 1
    print(f"{len(arrows)} flèches extraites : "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    if czi_path is None or not czi_path.exists():
        print("CZI introuvable : export CSV seul.")
        export_arrows_csv(out_dir / f"{xlsx_path.stem}_arrows.csv", arrows, {})
        return 0

    # Une SEULE lecture du CZI pour tout (détection, overlay, crops)
    data = load_raw(czi_path)
    channels = (Config.ch_white, Config.ch_green, Config.ch_red, Config.ch_blue)

    # 4. Détection des noyaux (détecteur du classifieur) + association
    cfg = Config()
    if args.detection_method:
        cfg.detection_method = args.detection_method
    if args.min_circularity > 0:
        cfg.min_circularity = args.min_circularity
    nuclei_det, scale_det = detect_nuclei_from_raw(
        data, channels[0], cfg, args.det_max_dim)
    matches = associate_arrows_to_nuclei(arrows, nuclei_det, scale_det,
                                         tol_px=args.tol_px)
    print_match_report(arrows, matches)

    # 3. Export CSV des cellules ciblées + noyau apparié
    csv_path = out_dir / f"{xlsx_path.stem}_arrows.csv"
    export_arrows_csv(csv_path, arrows, matches)
    print(f"\nCSV -> {csv_path}")

    # 5. Overlay PNG de vérification (sauf --crops-only)
    if not args.crops_only:
        composite, scale_vis = composite_from_raw(
            data, channels, None if args.full_res else args.max_dim)
        draw_gt(composite, arrows, matches, scale_vis,
                nuclei_det=nuclei_det, show_all_nuclei=args.show_all_nuclei)
        add_legend_gt(composite, arrows, matches)
        stem_overlay = f"{xlsx_path.stem}_overlay_fullres.png" if args.full_res \
            else f"{xlsx_path.stem}_overlay.png"
        overlay_path = out_dir / stem_overlay
        print("Écriture PNG (peut être long en pleine résolution)…")
        cv2.imwrite(str(overlay_path), composite)
        print(f"Overlay -> {overlay_path} "
              f"({composite.shape[1]}x{composite.shape[0]}, échelle {scale_vis:.3f})")
        del composite

    # 6. Crops pleine résolution
    if not args.no_crops and args.n_crops > 0:
        crops = save_verification_crops(out_dir, data, channels, arrows,
                                        matches, args.n_crops,
                                        nuclei_det=nuclei_det,
                                        scale_det=scale_det)
        print(f"Crops vérif. -> {crops[0].parent} ({len(crops)} fichiers)")

    # 7. Base d'entraînement (un dossier par couleur)
    if args.make_db:
        extract_dataset(out_dir, data, channels, arrows, matches,
                        patch_size=args.patch_size,
                        save_channels=args.save_channels,
                        nuclei_det=nuclei_det,
                        scale_det=scale_det,
                        negatives=max(0, args.negatives))

    del data
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
