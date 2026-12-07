#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
optimize_thresholds.py
----------------------
Optimisation bayesienne (Optuna TPE) des seuils du pipeline rule-based
contre les fleches GT annotees dans un XLSX ZEN.

Etage 1 (LENT)  : geometrie de detection - re-detect_nuclei a chaque essai.
Etage 2 (RAPIDE): seuils de classification - reutilise le cache.
Validation croisee spatiale K-fold (quadrants des pointes de fleches).

Usage :
    python optimize_thresholds.py <xlsx> --czi <czi> [--tol-px 40]
        [--n-folds 4] [--trials-s1 50] [--trials-s2 300]
        [--out presets/optimized.json]
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.cell_classifier_core import (
    Config,
    _ring_template,
    apply_detection_quality_filter,
    build_bg_map,
    build_composite,
    classify_and_render,
    detect_nuclei,
    find_nearest_nucleus,
    slow_params_snapshot,
    to_uint8,
)
from arrow_gt_extractor import (
    Arrow,
    NucleusMatch,
    associate_arrows_to_nuclei,
    load_raw,
    parse_legend,
    parse_arrows,
)

# GT label -> (is_green, is_red, is_blue)
LABEL_FLAGS: Dict[str, Tuple[bool, bool, bool]] = {
    "vert":  (True,  False, False),
    "rouge": (False, True,  False),
    "bleu":  (False, False, True),
    "jaune": (False, False, False),
}


# ------------------------------------------------------------------
#  DATA LOADING
# ------------------------------------------------------------------

def load_gt_arrows(xlsx_path: str) -> List[Arrow]:
    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    legend = parse_legend(wb)
    arrows = parse_arrows(Path(xlsx_path), legend)
    wb.close()
    if not arrows:
        raise ValueError(
            f"Aucune flèche GT détectée dans le fichier : {xlsx_path}\n"
            " Vérifiez que le fichier XLSX contient des annotations "
            "(colonnes 'arrow_x', 'arrow_y' ou légende valide).")
    counts = {}
    for a in arrows:
        counts[a.label] = counts.get(a.label, 0) + 1
    print(f"  {len(arrows)} fleches GT : {counts}")
    return arrows


def spatial_folds(arrows: List[Arrow], n_folds: int = 4) -> List[List[int]]:
    """Divise les flèches GT en pli pour validation croisée."""
    if n_folds < 2:
        raise ValueError(f"--n-folds doit être >= 2, reçu {n_folds}")
    if n_folds > len(arrows):
        raise ValueError(
            f"--n-folds ({n_folds}) > nombre de flèches ({len(arrows)}). "
            "Chaque pli aurait besoin d'au moins 1 flèche.")
    tips = np.array([(a.x2, a.y2) for a in arrows])
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    if n_folds == 4:
        mx = float(np.median(tips[:, 0]))
        my = float(np.median(tips[:, 1]))
        for i, a in enumerate(arrows):
            f = (0 if a.x2 < mx else 1) + (0 if a.y2 < my else 2)
            folds[f].append(i)
    else:
        order = np.argsort(tips[:, 0])
        chunk = len(order) // n_folds
        for k in range(n_folds):
            s = k * chunk
            e = s + chunk if k < n_folds - 1 else len(order)
            for idx in order[s:e]:
                folds[k].append(int(idx))
    for fi, f in enumerate(folds):
        labels = {}
        for idx in f:
            lb = arrows[idx].label
            labels[lb] = labels.get(lb, 0) + 1
        print(f"    Fold {fi}: {len(f)} fleches  {labels}")
    return folds


# ------------------------------------------------------------------
#  SCORING HELPERS
# ------------------------------------------------------------------

def detection_score(arrows_sub: List[Arrow], nuclei, scale_det: float,
                    tol_px: float) -> dict:
    matches = associate_arrows_to_nuclei(arrows_sub, nuclei, scale_det, tol_px)
    n_matched = len(matches)
    n_gt = len(arrows_sub)
    n_det = len(nuclei)
    recall = n_matched / n_gt if n_gt > 0 else 0.0
    prec = n_matched / n_det if n_det > 0 else 0.0
    f1 = 2 * recall * prec / (recall + prec) if (recall + prec) > 0 else 0.0
    return {"recall": recall, "precision_proxy": prec, "f1": f1,
            "n_matched": n_matched, "n_gt": n_gt, "n_det": n_det}


# Tolérances (px natifs) du balayage AP détection — analogue COCO
# AP@[.5:.95] : moyenne de la précision sur plusieurs rayons de matching.
AP_TOLERANCES_PX = (5.0, 10.0, 20.0, 30.0, 40.0)


def detection_ap_multi_tol(arrows_sub: List[Arrow], nuclei,
                           scale_det: float,
                           tols=AP_TOLERANCES_PX) -> dict:
    """Précision de détection à plusieurs tolérances de matching + AP.

    NB (audit R5) : AJI et Panoptic Quality exigent des masques GT ; les
    flèches ZEN ne fournissent que des POINTS, donc ces métriques ne sont
    pas calculables. L'AP multi-tolérance est la métrique rigoureuse
    équivalente pour des annotations par points (précision = moyenne des
    précisions aux différents rayons, cf. COCO mAP).

    Matching vectorisé (fast_match_count_scaled) : ~ms même sur 40k noyaux.
    """
    per_tol = {}
    for t in tols:
        n_match = fast_match_count(arrows_sub, nuclei, scale_det, t)
        n_det = len(nuclei)
        per_tol[float(t)] = {
            "n_matched": int(n_match),
            "recall": (n_match / len(arrows_sub)) if arrows_sub else 0.0,
            "precision": (n_match / n_det) if n_det > 0 else 0.0,
        }
    ap = float(np.mean([v["precision"] for v in per_tol.values()]))
    return {"ap": ap, "per_tolerance": per_tol,
            "n_gt": len(arrows_sub), "n_det": len(nuclei)}


def fast_match_count(arrows_sub: List[Arrow], nuclei, scale_det: float,
                     tol_px: float, batch: int = 256) -> int:
    """Compte les flèches appariées — version VECTORISÉE de
    associate_arrows_to_nuclei (plus proche noyau sous tolérance, pointe
    contenue dans le noyau acceptée d'office).

    Sert à la recherche de grille du filtre qualité (des centaines de
    combinaisons × des dizaines de milliers de noyaux) : le matcher exact
    (parcours Python par flèche) coûterait ~45 M d'opérations interprétées
    par combinaison. L'approximation ignore la priorité « plus petit noyau
    contenant » en cas d'imbrication — négligeable pour ordonner des
    combinaisons ; la meilleure est toujours re-notée par detection_score.
    """
    if not arrows_sub or len(nuclei) == 0:
        return 0
    tips = np.array([(a.x2 / scale_det, a.y2 / scale_det) for a in arrows_sub],
                    dtype=np.float32)
    nxy = np.array([(n[0], n[1]) for n in nuclei], dtype=np.float32)
    rad = np.array([max(float(n[3]), 1.0) for n in nuclei], dtype=np.float32)
    tol = np.float32(tol_px / scale_det)
    matched = 0
    for s in range(0, len(tips), batch):
        chunk = tips[s:s + batch]                                   # (B,2)
        d2 = ((chunk[:, None, :] - nxy[None, :, :]) ** 2).sum(-1)   # (B,N)
        j = np.argmin(d2, axis=1)
        dmin = np.sqrt(d2[np.arange(len(chunk), dtype=np.int64), j])
        ok = (dmin <= rad[j]) | (dmin <= tol)
        matched += int(ok.sum())
    return matched


def classification_score(results, arrows_sub: List[Arrow],
                         matches: Dict[int, NucleusMatch]) -> dict:
    tp = {"green": 0, "red": 0, "blue": 0}
    fp = {"green": 0, "red": 0, "blue": 0}
    fn = {"green": 0, "red": 0, "blue": 0}
    n_eval = 0
    for a in arrows_sub:
        m = matches.get(a.arrow_id)
        if m is None:
            continue
        _, _, pg, pr, pb, _ = results[m.nuc_idx]
        gt_label = a.label.strip().lower()
        gg, gr, gb = LABEL_FLAGS.get(gt_label, (False, False, False))
        for color, pred, gt in [("green", pg, gg), ("red", pr, gr),
                                ("blue", pb, gb)]:
            if gt and pred:
                tp[color] += 1
            elif not gt and pred:
                fp[color] += 1
            elif gt and not pred:
                fn[color] += 1
        n_eval += 1
    f1s = {}
    for c in ("green", "red", "blue"):
        d = 2 * tp[c] + fp[c] + fn[c]
        f1s[c] = (2 * tp[c] / d) if d > 0 else 0.0
    macro = sum(f1s.values()) / 3
    return {"macro_f1": macro, "f1_per_color": f1s,
            "tp": dict(tp), "fp": dict(fp), "fn": dict(fn),
            "n_evaluated": n_eval}


# ------------------------------------------------------------------
#  OPTIMIZER
# ------------------------------------------------------------------

class _FixedTrial:
    """Simule un optimum Optuna pour un parametre fixe (Cellpose single-pass)."""
    def __init__(self, value, params, user_attrs):
        self.number = 0
        self.value = value
        self.params = params
        self.user_attrs = user_attrs


class Optimizer:

    def __init__(self, xlsx_path: str, czi_path: str, tol_px: float = 40.0,
                 det_max_dim: int = 8192, detection_method: str = "watershed",
                 cellpose_diameter: Optional[float] = None,
                 cellpose_gpu: bool = True,
                 cellpose_cellprob: float = 0.0,
                 cellpose_flow: float = 0.4,
                 cellpose_white_smooth: float = 0.0,
                 s1_min_recall: float = 0.95,
                 gt_diameter_native: float = 25.0):
        self.tol_px = tol_px
        self.det_max_dim = det_max_dim
        self.detection_method = detection_method
        self.cellpose_diameter = cellpose_diameter
        self.cellpose_gpu = cellpose_gpu
        self.cellpose_cellprob = cellpose_cellprob
        self.cellpose_flow = cellpose_flow
        self.cellpose_white_smooth = cellpose_white_smooth
        # Plancher de rappel pour l'objectif S1 (maximisation du F1) : en
        # dessous, le score est pénalisé quadratiquement — on ne sacrifie
        # plus les vrais noyaux au profit de la précision.
        self.s1_min_recall = s1_min_recall
        # Diamètre natif médian des noyaux GT (px NATIFS, mesuré sur les
        # flèches : rayon médian ~12.5 px → diamètre ~25 px). Sert à
        # centrer la plage de recherche du diamètre Cellpose sur l'échelle
        # réelle des noyaux (voir _s1_diameter_range) — l'ancienne plage
        # fixe 20-60 px dét. expliquait la sur-détection ×33 (débris).
        self.gt_diameter_native = gt_diameter_native
        self.czi_path = str(czi_path)
        self.no_cache = False
        self.img_uint16 = None
        self.native_h = 0
        self.native_w = 0
        print("Chargement fleches GT...")
        self.arrows = load_gt_arrows(xlsx_path)

    # -- CZI lazy load / free (relief memoire + rend < detection victime) --

    def _ensure_czi(self):
        if self.img_uint16 is None:
            print("Chargement CZI (uint16, ~3 Go RAM)...")
            t0 = time.time()
            self.img_uint16 = load_raw(Path(self.czi_path))
            self.native_h = int(self.img_uint16.shape[-2])
            self.native_w = int(self.img_uint16.shape[-1])
            print(f"  CZI : {self.native_w}x{self.native_h} uint16"
                  f"  ({time.time()-t0:.1f}s)")

    def _free_czi(self):
        if self.img_uint16 is not None:
            self.img_uint16 = None
            gc.collect()

    # -- Cache disque de la detection Cellpose + features radiales -------

    def _cellpose_cache_path(self, params: dict) -> Path:
        sig = json.dumps(params, sort_keys=True) + "|" + self.czi_path
        h = hashlib.md5(sig.encode("utf-8")).hexdigest()[:12]
        return Path(self.czi_path).parent / f"cellpose_cache_{h}.npz"

    def _save_cellpose_cache(self, path: Path, det: dict, cached: dict,
                             s2_feat: dict):
        nuclei = np.asarray(det["nuclei"], dtype=np.int64).reshape(-1, 4)
        arrs = {
            "nuclei": nuclei,
            "scale_det": np.float64(det["scale_det"]),
            "n_ws": np.int64(det["n_ws"]),
            "median_r": np.float64(det["median_r"]),
            "W": np.int64(cached["W"]),
            "H": np.int64(cached["H"]),
            "native_h": np.int64(self.native_h),
            "native_w": np.int64(self.native_w),
        }
        # Pool brut de détection + features qualité (pour re-filtrer ou
        # relancer la recherche de grille sans ré-inférence Cellpose).
        pool = det.get("pool")
        if pool and pool.get("nuclei"):
            arrs["pool_nuclei"] = np.asarray(pool["nuclei"],
                                             dtype=np.int64).reshape(-1, 4)
            arrs["pool_area"] = np.asarray(pool["feats"]["area"])
            arrs["pool_circ"] = np.asarray(pool["feats"]["circ"])
            arrs["pool_mean_white"] = np.asarray(pool["feats"]["mean_white"])
            arrs["pool_rel_white"] = np.asarray(pool["feats"]["rel_white"])
        for k, v in s2_feat.items():
            if isinstance(v, dict):
                for s, a in v.items():
                    arrs[f"{k}__{s}"] = np.asarray(a)
            else:
                arrs[k] = np.asarray(v)
        np.savez_compressed(str(path), **arrs)
        print(f"  [cache] detection + features sauvegardees -> "
              f"{path.name}")

    def _load_cellpose_cache(self, path: Path) -> Tuple[dict, dict, dict]:
        z = np.load(str(path))
        nuclei = [tuple(int(x) for x in r) for r in z["nuclei"]]
        scale_det = float(z["scale_det"])
        n_ws = int(z["n_ws"])
        median_r = float(z["median_r"])
        W = int(z["W"])
        H = int(z["H"])
        det = {
            "nuclei": nuclei, "scale_det": scale_det,
            "n_ws": n_ws, "median_r": median_r,
        }
        cached = {
            "W": W, "H": H,
            "nuclei": nuclei, "n_ws_split": n_ws,
            "blobs": [], "median_single": median_r,
            "native_scale": float(max(H, W) / min(H, W)),
            "slow_params": None,
        }
        feat = {"n": len(nuclei)}
        stat_names = ("mean", "p95", "p90", "max")
        for k in ("loc_g", "loc_r", "loc_b", "g_ring", "g_disk",
                  "b_inner", "b_outer"):
            feat[k] = z[k]
        feat["r_inner"] = {s: z[f"r_inner__{s}"] for s in stat_names}
        feat["r_outer"] = {s: z[f"r_outer__{s}"] for s in stat_names}
        # Pool brut (si présent dans le cache) : permet de re-filtrer ou de
        # relancer la recherche de grille sans ré-inférence Cellpose.
        if "pool_nuclei" in z:
            pool_nuc = [tuple(int(x) for x in row) for row in z["pool_nuclei"]]
            det["pool"] = {
                "nuclei": pool_nuc,
                "blobs": [],
                "feats": {
                    "area": z["pool_area"],
                    "circ": z["pool_circ"],
                    "mean_white": z["pool_mean_white"],
                    "rel_white": (z["pool_rel_white"]
                                  if "pool_rel_white" in z
                                  else np.ones_like(z["pool_area"])),
                },
                "rel_grid": 8,
                "n_ws_split": n_ws,
                "median_single": median_r,
                "n_labels_total": len(pool_nuc),
                "n_area_dropped": 0,
            }
        else:
            det["pool"] = None
        print(f"  [cache] charge depuis disque ({len(nuclei)} noyaux, "
              f"features pretes) - detection et CZI sautes")
        return det, cached, feat

    # -- Detection (reuses cached uint16, no disk I/O) ----------------

    def _detect(self, cfg: Config) -> dict:
        self._ensure_czi()
        white_u8 = to_uint8(
            self.img_uint16[cfg.ch_white], cfg.max_dim,
            cfg.white_clip_low, cfg.white_clip_high, cfg.white_gamma,
        )
        if cfg.detection_method == "cellpose":
            nuclei, n_ws, median_r, pool = self._detect_cellpose_tiled(white_u8, cfg)
        else:
            nuclei, n_ws, _blobs, median_r = detect_nuclei(white_u8, cfg)
            pool = None
        scale_det = self.native_w / white_u8.shape[1]
        return {"nuclei": nuclei, "scale_det": scale_det, "white_u8": white_u8,
                "n_ws": n_ws, "median_r": median_r, "pool": pool}

    def _apply_pool_filter(self, det: dict, cfg: Config) -> List:
        """(Re)filtre det['pool'] avec la config courante et remplace
        det['nuclei']. Retourne la liste filtrée (référence = det['nuclei']).
        white_u8 peut être absent (cache disque) : le rel_white précalculé
        du pool suffit alors."""
        pool = det.get("pool")
        if not pool:
            return det["nuclei"]
        nuclei, _blobs, _keep = apply_detection_quality_filter(
            pool, det.get("white_u8"), cfg)
        det["nuclei"] = nuclei
        return nuclei

    def _optimize_quality_filters(self, det: dict, train_arrows: List[Arrow]) -> dict:
        """Recherche de GRILLE du filtre qualité post-détection (pool Cellpose).

        Contrairement au S1 Optuna, aucune ré-inférence : les features
        (aire, circularité, intensité relative) sont déjà calculées par
        noyau du pool ; chaque combinaison = un masque booléen (~ms).
        Objectif : maximiser le F1 de détection (rappel plafonné par
        s1_min_recall) contre les flèches GT d'entraînement du fold.

        Retourne la meilleure combinaison {min_area, min_circularity,
        det_rel_white} + le score exact (detection_score) associé.
        """
        pool = det.get("pool")
        if not pool or not pool.get("nuclei"):
            return None
        scale_det = det["scale_det"]
        grid_area = (20, 40, 80, 150)
        grid_circ = (0.0, 0.2, 0.4, 0.6)
        grid_rel = (0.0, 1.2, 1.6, 2.0, 2.5, 3.0)

        feats = pool["feats"]
        white_u8 = det.get("white_u8")
        areas = feats["area"]
        circs = feats["circ"]
        mean_white = feats.get("mean_white")
        nxy = np.array([(n[0], n[1]) for n in pool["nuclei"]], dtype=np.float32)
        rad = np.array([max(float(n[3]), 1.0) for n in pool["nuclei"]],
                       dtype=np.float32)
        tips = np.array([(a.x2 / scale_det, a.y2 / scale_det)
                         for a in train_arrows], dtype=np.float32)
        tol = np.float32(self.tol_px / scale_det)

        def _recall_prec(n_mask: np.ndarray) -> Tuple[float, float, int]:
            n_det = int(n_mask.sum())
            if n_det == 0:
                return 0.0, 0.0, 0
            nxy_m = nxy[n_mask]
            rad_m = rad[n_mask]
            matched = 0
            for s in range(0, len(tips), 256):
                chunk = tips[s:s + 256]
                d2 = ((chunk[:, None, :] - nxy_m[None, :, :]) ** 2).sum(-1)
                j = np.argmin(d2, axis=1)
                dmin = np.sqrt(d2[np.arange(len(chunk), dtype=np.int64), j])
                ok = (dmin <= rad_m[j]) | (dmin <= tol)
                matched += int(ok.sum())
            recall = matched / len(tips)
            prec = matched / n_det
            return recall, prec, n_det

        if "rel_white" in feats:
            rel_white = feats["rel_white"]
        else:
            # Ancien cache sans rel_white précalculé : recalcul depuis
            # mean_white + carte de fond (white_u8 requis).
            bg_white = build_bg_map(white_u8, 8)
            cxs = np.clip(nxy[:, 0].astype(np.int64), 0, white_u8.shape[1] - 1)
            cys = np.clip(nxy[:, 1].astype(np.int64), 0, white_u8.shape[0] - 1)
            bg_at = np.maximum(bg_white[cys, cxs].astype(np.float32), 1.0)
            rel_white = mean_white.astype(np.float32) / bg_at

        best = None
        for ma in grid_area:
            m_area = areas >= ma
            if not m_area.any():
                continue
            for mc in grid_circ:
                m_circ = m_area & (circs >= mc if mc > 0 else m_area)
                for mr in grid_rel:
                    m_rel = (rel_white >= mr) if mr > 0 else None
                    mask = m_circ & m_rel if m_rel is not None else m_circ
                    recall, prec, n_det = _recall_prec(mask)
                    f1 = (2 * recall * prec / (recall + prec)
                          if (recall + prec) > 0 else 0.0)
                    if recall < self.s1_min_recall:
                        score = f1 * (recall / self.s1_min_recall) ** 2
                    else:
                        score = f1
                    if best is None or score > best["score"]:
                        best = {
                            "min_area": ma, "min_circularity": mc,
                            "det_rel_white": mr, "score": score,
                            "f1": f1, "recall": recall, "prec": prec,
                            "n_det": n_det,
                        }
        return best

    def _detect_cellpose_tiled(self, white_u8: np.ndarray, cfg: Config,
                               tile: int = 1024, overlap: int = 64):
        """Detection Cellpose par tuiles pour eviter de saturer la RAM.

        Cellpose sur une image 7465x8192 entiere sature les ~32 Go de RAM
        (accumulation des yf float64 de toutes les tuiles GPU). On decoupe
        le canal blanc en tuiles avec recouvrement, on lance Cellpose sur
        chaque tuile independamment (1 seule tuile en RAM a la fois), puis
        on recombine en ne gardant, pour chaque tuile, que les noyaux dont
        le centre tombe dans l'interieur (zone sans recouvrement) de la
        tuile. Les tuiles adjacentes ont des interieurs disjoints -> aucun
        double-comptage, sauf qu'on conserve les noyaux de bord d'image.
        """
        h, w = white_u8.shape
        step_y = tile - overlap
        step_x = tile - overlap
        y0s = list(range(0, h, step_y))
        x0s = list(range(0, w, step_x))
        if y0s[-1] + tile < h:
            y0s.append(h - tile)
        if x0s[-1] + tile < w:
            x0s.append(w - tile)

        half = overlap // 2
        records = []
        pool_feats = {"area": [], "circ": [], "mean_white": [], "rel_white": []}
        n_tiles = 0
        for y0 in y0s:
            y1 = min(y0 + tile, h)
            for x0 in x0s:
                x1 = min(x0 + tile, w)
                # Zone interieure (sans recouvrement) de cette tuile
                in_y0 = y0 if y0 == 0 else y0 + half
                in_y1 = y1 if y1 == h else y1 - half
                in_x0 = x0 if x0 == 0 else x0 + half
                in_x1 = x1 if x1 == w else x1 - half
                if in_x1 - in_x0 < 1 or in_y1 - in_y0 < 1:
                    continue
                sub = white_u8[y0:y1, x0:x1]
                sub_cfg = dataclasses.replace(cfg)
                sub_cfg.cellpose_diameter = cfg.cellpose_diameter
                # return_pool=True : noyaux SANS le filtre qualité (la
                # recherche de grille veut le pool brut, features incluses).
                _nk, _nws, _bl, _mr, _ndrop, pool_k = detect_nuclei(
                    sub, sub_cfg, return_pool=True)
                if pool_k is not None:
                    # Même règle anti-doublon que pour records : on ne garde
                    # que les noyaux (et features alignées) dont le centre
                    # tombe dans l'intérieur de CETTE tuile.
                    for k_i, (cx, cy, area, r_est) in enumerate(pool_k["nuclei"]):
                        gx = int(cx) + x0
                        gy = int(cy) + y0
                        if in_x0 <= gx < in_x1 and in_y0 <= gy < in_y1:
                            records.append((gx, gy, int(area), int(r_est)))
                            pool_feats["area"].append(pool_k["feats"]["area"][k_i])
                            pool_feats["circ"].append(pool_k["feats"]["circ"][k_i])
                            pool_feats["mean_white"].append(
                                pool_k["feats"]["mean_white"][k_i])
                            pool_feats["rel_white"].append(
                                pool_k["feats"]["rel_white"][k_i])
                n_tiles += 1
                n_inside = sum(
                    in_x0 <= (r[0] + x0) < in_x1 and in_y0 <= (r[1] + y0) < in_y1
                    for r in _nk
                )
                print(f"    [cellpose tiled] tuile {n_tiles} "
                      f"x=[{x0},{x1}) y=[{y0},{y1}) : {len(_nk)} noyaux, "
                      f"{n_inside} gardes",
                      flush=True)

        # Pool fusionné aligné sur `records` (mêmes objets, mêmes indices) :
        # la recherche de grille du filtre qualité s'y applique par masques.
        merged_pool = {
            "nuclei": list(records),
            "blobs": [],
            "feats": {
                "area": np.asarray(pool_feats["area"], dtype=np.float64),
                "circ": np.asarray(pool_feats["circ"], dtype=np.float64),
                "mean_white": np.asarray(pool_feats["mean_white"], dtype=np.float64),
                "rel_white": np.asarray(pool_feats["rel_white"], dtype=np.float64),
            },
            "rel_grid": 8,
            "n_ws_split": 0,
            "median_single": 0.0,
            "n_labels_total": len(records),
            "n_area_dropped": 0,
        }
        print(f"    [cellpose tiled] {n_tiles} tuiles -> {len(records)} noyaux combinés")
        # Filtre qualité de l'essai/config (circ + intensité relative) sur le
        # pool fusionné : `records` renvoyé est FILTRÉ, merged_pool reste
        # brut (la recherche de grille S1 s'en sert, sans ré-inférence).
        nuclei_f, _blobs_f, _keep_f = apply_detection_quality_filter(
            merged_pool, white_u8, cfg)
        if len(nuclei_f) != len(records):
            print(f"    [cellpose tiled] filtre qualité : "
                  f"{len(nuclei_f)}/{len(records)} noyaux retenus")
        records = nuclei_f
        median_r = 0.0
        if records:
            median_r = float(np.median([r[3] for r in records]))
        return records, 0, median_r, merged_pool

    def _build_cached(self, cfg: Config, det: dict) -> dict:
        self._ensure_czi()
        white_u8 = det["white_u8"]
        green_u8 = to_uint8(self.img_uint16[cfg.ch_green], cfg.max_dim,
                            cfg.green_clip_low, cfg.green_clip_high,
                            cfg.green_gamma)
        red_u8 = to_uint8(self.img_uint16[cfg.ch_red], cfg.max_dim,
                          cfg.red_clip_low, cfg.red_clip_high, cfg.red_gamma)
        blue_u8 = to_uint8(self.img_uint16[cfg.ch_blue], cfg.max_dim,
                           cfg.blue_clip_low, cfg.blue_clip_high,
                           cfg.blue_gamma)
        composite = build_composite(green_u8, red_u8, blue_u8, white_u8)
        H, W = white_u8.shape
        ns = max(self.native_h, self.native_w) / max(H, W)
        return {
            "W": W, "H": H,
            "white_u8": white_u8, "green_u8": green_u8,
            "red_u8": red_u8, "blue_u8": blue_u8,
            "composite": composite, "native_composite": None,
            "nuclei": det["nuclei"], "n_ws_split": det["n_ws"],
            "blobs": [], "median_single": det["median_r"],
            "slow_params": slow_params_snapshot(cfg),
            "native_scale": float(ns),
        }

    # -- Config builders -----------------------------------------------

    @staticmethod
    def _cfg_s1(params: dict) -> Config:
        cfg = Config()
        cfg.czi_path = ""
        cfg.max_dim = 8192
        cfg.min_area = int(params["s1_min_area"])
        cfg.max_area = int(params["s1_max_area"])
        cfg.merge_ratio = float(params["s1_merge_ratio"])
        cfg.nucleus_r = int(params["s1_nucleus_r"])
        cfg.halo_r = int(params["s1_halo_r"])
        cfg.white_clip_low = float(params["s1_white_clip_low"])
        cfg.white_clip_high = float(params["s1_white_clip_high"])
        cfg.white_gamma = float(params["s1_white_gamma"])
        cfg.min_circularity = float(params["s1_min_circularity"])
        cfg.local_threshold = bool(params["s1_local_threshold"])
        cfg.bg_grid = int(params["s1_bg_grid"])
        cfg.bg_floor_frac = float(params["s1_bg_floor_frac"])
        if "s1_detection_method" in params and params["s1_detection_method"] == "cellpose":
            cfg.detection_method = "cellpose"
            cfg.cellpose_diameter = params.get("s1_cellpose_diameter")
            cfg.cellpose_gpu = bool(params.get("s1_cellpose_gpu", True))
            cfg.cellpose_cellprob = float(params.get("s1_cellpose_cellprob", 0.0))
            cfg.cellpose_flow = float(params.get("s1_cellpose_flow", 0.4))
            cfg.cellpose_white_smooth = float(
                params.get("s1_cellpose_white_smooth", 0.0))
            cfg.det_rel_white = float(params.get("s1_det_rel_white", 0.0))
        return cfg

    @staticmethod
    def _cfg_s2(s1_cfg: Config, params: dict) -> Config:
        cfg = dataclasses.replace(s1_cfg)
        cfg.green_thresh = int(params["s2_green_thresh"])
        cfg.green_bg_ratio = float(params["s2_green_bg_ratio"])
        cfg.red_thresh = int(params["s2_red_thresh"])
        cfg.red_stat = str(params["s2_red_stat"])
        cfg.red_bg_ratio = float(params["s2_red_bg_ratio"])
        cfg.red_not_greener = bool(params["s2_red_not_greener"])
        cfg.blue_thresh = int(params["s2_blue_thresh"])
        cfg.blue_bg_ratio = float(params["s2_blue_bg_ratio"])
        return cfg

    # -- Optuna objectives ---------------------------------------------

    def _s1_diameter_range(self) -> Tuple[float, float]:
        """Plage de recherche du diamètre Cellpose, centrée sur l'échelle
        réelle des noyaux.

        Le diamètre GT est connu en px NATIFS (flèches) ; la détection a
        lieu à l'échelle max_dim → diamètre en px DÉTECTION =
        gt_diameter_native / scale_det. On balaye ±40 % autour de ce
        centre (plancher 3 px, plafond 60 px, recherche log).
        """
        if self.native_w <= 0:
            self._ensure_czi()
        scale_det = max(self.native_w / max(self.det_max_dim, 1), 1e-6)
        d_center = max(self.gt_diameter_native / scale_det, 3.0)
        lo = max(3.0, d_center * 0.6)
        hi = min(60.0, d_center * 1.8)
        print(f"  [S1] echelle det. estimee ~{scale_det:.2f}x -> diametre "
              f"Cellpose cherche dans [{lo:.1f}, {hi:.1f}] px det. "
              f"(noyaux GT ~{self.gt_diameter_native:.0f} px natifs)")
        return lo, hi

    def _obj_s1(self, trial, train_arrows):
        if self.detection_method == "cellpose":
            d_lo, d_hi = self._s1_diameter_range()
            p = {
                "s1_detection_method": "cellpose",
                "s1_cellpose_diameter": trial.suggest_float(
                    "s1_cellpose_diameter", d_lo, d_hi),
                "s1_cellpose_gpu": self.cellpose_gpu,
                "s1_min_area": trial.suggest_int("s1_min_area", 20, 500, log=True),
                "s1_max_area": trial.suggest_int("s1_max_area", 2000, 100000, log=True),
                "s1_nucleus_r": trial.suggest_int("s1_nucleus_r", 8, 20),
                "s1_halo_r": trial.suggest_int("s1_halo_r", 30, 80),
                "s1_white_clip_low": trial.suggest_float("s1_white_clip_low", 0.0, 5.0),
                "s1_white_clip_high": trial.suggest_float("s1_white_clip_high", 95.0, 100.0),
                "s1_white_gamma": trial.suggest_float("s1_white_gamma", 0.5, 2.0),
                "s1_min_circularity": trial.suggest_float("s1_min_circularity", 0.0, 0.8),
                "s1_det_rel_white": trial.suggest_float("s1_det_rel_white", 0.0, 3.0),
                "s1_local_threshold": False,
                "s1_bg_grid": 10,
                "s1_bg_floor_frac": 0.3,
            }
        else:
            p = {
                "s1_min_area":       trial.suggest_int("s1_min_area", 20, 500, log=True),
                "s1_max_area":       trial.suggest_int("s1_max_area", 2000, 100000, log=True),
                "s1_merge_ratio":    trial.suggest_float("s1_merge_ratio", 1.0, 3.0),
                "s1_nucleus_r":      trial.suggest_int("s1_nucleus_r", 5, 30),
                "s1_halo_r":         trial.suggest_int("s1_halo_r", 20, 80),
                "s1_white_clip_low": trial.suggest_float("s1_white_clip_low", 0.0, 5.0),
                "s1_white_clip_high":trial.suggest_float("s1_white_clip_high", 95.0, 100.0),
                "s1_white_gamma":    trial.suggest_float("s1_white_gamma", 0.5, 2.0),
                "s1_min_circularity":trial.suggest_float("s1_min_circularity", 0.0, 0.8),
                "s1_local_threshold":trial.suggest_categorical("s1_local_threshold", [False, True]),
                "s1_bg_grid":        trial.suggest_int("s1_bg_grid", 4, 16),
                "s1_bg_floor_frac":  trial.suggest_float("s1_bg_floor_frac", 0.05, 0.5),
            }
        cfg = self._cfg_s1(p)
        try:
            det = self._detect(cfg)
        except Exception as e:
            print(f"      S1#{trial.number} FAIL: {e}")
            return 0.0
        sc = detection_score(train_arrows, det["nuclei"], det["scale_det"],
                             self.tol_px)
        recall = sc["recall"]
        f1 = sc["f1"]
        n_det = sc["n_det"]
        n_gt = len(train_arrows)
        # Objectif F1-first : trouve tous les GT (rappel) en pénalisant les
        # détections parasites (précision). Un plancher de rappel doux
        # (s1_min_recall) évite de sacrifier les vrais noyaux : en dessous,
        # le F1 est multiplié par (recall/plancher)² — pénalité continue.
        _ = n_gt
        if recall < self.s1_min_recall:
            score = f1 * (recall / max(self.s1_min_recall, 1e-9)) ** 2
        else:
            score = f1
        trial.set_user_attr("recall", recall)
        trial.set_user_attr("f1", f1)
        trial.set_user_attr("prec", sc["precision_proxy"])
        trial.set_user_attr("n_det", n_det)
        return score

    # ------------------------------------------------------------------
    #  S2 vectorisé : précalcule les features radiales UNE FOIS par fold,
    #  puis chaque essai Optuna évalue les seuils en numpy (~ms) au lieu de
    #  reclassifier les ~62k noyaux en boucle Python (~65s/essai). Rend la
    #  réoptimisation complète de la classification faisable en minutes.
    # ------------------------------------------------------------------

    _RED_STATS = ("mean", "p95", "p90", "max")

    @staticmethod
    def _ring_stats_batch(ch: np.ndarray, cxs: np.ndarray, cys: np.ndarray,
                          r_inner: int, r_outer: int, stats: Tuple[str, ...],
                          batch: int = 1200) -> Dict[str, np.ndarray]:
        """Stats d'annulaire [r_inner, r_outer], vectorisées par lots.

        Rassemble en une seule opération numpy (indexation avancée sur
        l'image aplatie) les pixels de l'annulaire pour un lot de noyaux,
        puis calcule chaque statistique en ignorant les pixels hors bornes
        (mis à NaN). Reproduit EXACTEMENT sample_ring :
          - mean  -> somme des valides / nb de valides (NaN ignorés)
          - max   -> max des valides
          - p95/p90 -> np.percentile (méthode linear) sur les valides,
                       que np.nanpercentile reproduit en ignorant les NaN.
        Retourne un dict {stat: array(n)}.
        """
        dy, dx = _ring_template(r_inner, r_outer)
        H, W = ch.shape
        n_tot = len(cxs)
        flat = ch.ravel()
        results = {s: np.empty(n_tot, dtype=np.float64) for s in stats}
        for s0 in range(0, n_tot, batch):
            e = min(s0 + batch, n_tot)
            cxb = cxs[s0:e]
            cyb = cys[s0:e]
            Y = cyb[:, None] + dy[None, :]          # (B, P)
            X = cxb[:, None] + dx[None, :]
            valid = (Y >= 0) & (Y < H) & (X >= 0) & (X < W)
            idx = np.clip(Y, 0, H - 1) * W + np.clip(X, 0, W - 1)
            vals = flat[idx].astype(np.float64)
            vals = np.where(valid, vals, np.nan)
            with np.errstate(all="ignore"):
                if "mean" in stats:
                    cnts = np.count_nonzero(~np.isnan(vals), axis=1)
                    sums = np.nansum(vals, axis=1)
                    results["mean"][s0:e] = np.where(
                        cnts > 0, sums / np.maximum(cnts, 1), 0.0)
                if "max" in stats:
                    mx = np.nanmax(vals, axis=1)
                    results["max"][s0:e] = np.where(np.isnan(mx), 0.0, mx)
                for pname, p in (("p95", 95), ("p90", 90)):
                    if pname in stats:
                        pr = np.nanpercentile(vals, p, axis=1)
                        results[pname][s0:e] = np.where(
                            np.isnan(pr), 0.0, pr)
        return results

    def _s2_feature_cache(self, cached: dict, cfg: Config) -> dict:
        nuclei = cached["nuclei"]
        g_u8 = cached["green_u8"]
        r_u8 = cached["red_u8"]
        b_u8 = cached["blue_u8"]
        nr = cfg.nucleus_r
        hr = cfg.halo_r

        bg_g = build_bg_map(g_u8, cfg.bg_grid)
        bg_r = build_bg_map(r_u8, cfg.bg_grid)
        bg_b = build_bg_map(b_u8, cfg.bg_grid)
        floor_g = cfg.bg_floor_frac * float(np.median(g_u8))
        floor_r = cfg.bg_floor_frac * float(np.median(r_u8))
        floor_b = cfg.bg_floor_frac * float(np.median(b_u8))

        n = len(nuclei)
        cxs = np.array([nc[0] for nc in nuclei], dtype=np.int64)
        cys = np.array([nc[1] for nc in nuclei], dtype=np.int64)

        loc_g = np.maximum(bg_g[cys, cxs], floor_g)
        loc_r = np.maximum(bg_r[cys, cxs], floor_r)
        loc_b = np.maximum(bg_b[cys, cxs], floor_b)

        g_ring = self._ring_stats_batch(g_u8, cxs, cys, nr, hr, ("mean",))["mean"]
        g_disk = self._ring_stats_batch(g_u8, cxs, cys, 0, hr, ("mean",))["mean"]
        r_inner = self._ring_stats_batch(r_u8, cxs, cys, 0, nr, self._RED_STATS)
        r_outer = self._ring_stats_batch(r_u8, cxs, cys, nr, hr, self._RED_STATS)
        b_inner = self._ring_stats_batch(b_u8, cxs, cys, 0, nr, ("mean",))["mean"]
        b_outer = self._ring_stats_batch(b_u8, cxs, cys, nr, hr, ("mean",))["mean"]

        return {
            "n": n,
            "loc_g": loc_g, "loc_r": loc_r, "loc_b": loc_b,
            "g_ring": g_ring, "g_disk": g_disk,
            "r_inner": r_inner, "r_outer": r_outer,
            "b_inner": b_inner, "b_outer": b_outer,
        }

    def _fast_s2_pred(self, feat: dict, params: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calcul vectorisé des booléens (is_green, is_red, is_blue) pour
        tous les noyaux à partir des features précalculées."""
        is_g = (feat["g_ring"] >= params["s2_green_thresh"]) & (
            feat["g_ring"] >= params["s2_green_bg_ratio"] * feat["loc_g"])

        stat = params["s2_red_stat"]
        r_best = np.maximum(feat["r_inner"][stat], feat["r_outer"][stat])
        is_r = (r_best >= params["s2_red_thresh"]) & (
            r_best >= params["s2_red_bg_ratio"] * feat["loc_r"])
        if params["s2_red_not_greener"]:
            is_r = is_r & (r_best > feat["g_disk"])

        b_best = np.maximum(feat["b_inner"], feat["b_outer"])
        is_b = (b_best >= params["s2_blue_thresh"]) & (
            b_best >= params["s2_blue_bg_ratio"] * feat["loc_b"])

        return is_g, is_r, is_b

    def _fast_s2_score(self, feat: dict, params: dict, train_arrows,
                       train_matches) -> Tuple[float, dict]:
        """Métrique classification exacte-compatible (macro F1) en numpy."""
        pg, pr, pb = self._fast_s2_pred(feat, params)
        tp = {"green": 0, "red": 0, "blue": 0}
        fp = {"green": 0, "red": 0, "blue": 0}
        fn = {"green": 0, "red": 0, "blue": 0}
        for a in train_arrows:
            m = train_matches.get(a.arrow_id)
            if m is None:
                continue
            k = m.nuc_idx
            gt_label = a.label.strip().lower()
            gg, gr, gb = LABEL_FLAGS.get(gt_label, (False, False, False))
            for color, pred, gt in [("green", pg[k], gg), ("red", pr[k], gr),
                                    ("blue", pb[k], gb)]:
                if gt and pred:
                    tp[color] += 1
                elif not gt and pred:
                    fp[color] += 1
                elif gt and not pred:
                    fn[color] += 1
        f1s = {}
        for c in ("green", "red", "blue"):
            d = 2 * tp[c] + fp[c] + fn[c]
            f1s[c] = (2 * tp[c] / d) if d > 0 else 0.0
        macro = sum(f1s.values()) / 3
        return macro, f1s

    def _obj_s2(self, trial, cached, s1_cfg, train_arrows, train_matches,
                feat: Optional[dict] = None, fast_row_cache: Optional[list] = None):
        p = {
            "s2_green_thresh":    trial.suggest_int("s2_green_thresh", 5, 100),
            "s2_green_bg_ratio":  trial.suggest_float("s2_green_bg_ratio", 0.5, 5.0),
            "s2_red_thresh":      trial.suggest_int("s2_red_thresh", 5, 150),
            "s2_red_stat":        trial.suggest_categorical("s2_red_stat", ["mean", "p95", "p90", "max"]),
            "s2_red_bg_ratio":    trial.suggest_float("s2_red_bg_ratio", 0.5, 5.0),
            "s2_red_not_greener": trial.suggest_categorical("s2_red_not_greener", [False, True]),
            "s2_blue_thresh":     trial.suggest_int("s2_blue_thresh", 5, 100),
            "s2_blue_bg_ratio":   trial.suggest_float("s2_blue_bg_ratio", 0.5, 5.0),
        }
        if feat is not None:
            macro, fc = self._fast_s2_score(feat, p, train_arrows, train_matches)
            trial.set_user_attr("f1c", fc)
            return macro
        cfg = self._cfg_s2(s1_cfg, p)
        try:
            res = classify_and_render(cfg, cached)
        except Exception as e:
            print(f"      S2#{trial.number} FAIL: {e}")
            return 0.0
        sc = classification_score(res["results"], train_arrows, train_matches)
        fc = sc["f1_per_color"]
        trial.set_user_attr("f1c", fc)
        trial.set_user_attr("n_eval", sc["n_evaluated"])
        return sc["macro_f1"]

    # -- Main loop -----------------------------------------------------

    def run(self, n_folds=4, n_trials_s1=50, n_trials_s2=300,
            out_path=None):
        # Validation des paramètres (A1, A2 selon audit 18/11/2026)
        if n_folds < 2:
            raise ValueError(f"--n-folds doit être >= 2, reçu {n_folds}")
        if n_trials_s1 < 1 and n_trials_s2 < 1:
            raise SystemExit(
                "Erreur : --trials-s1 et --trials-s2 ne peuvent pas tous deux être < 1.\n"
                " Au moins un essai est requis pour commencer l'optimisation.")
        if n_trials_s1 < 1 and self.detection_method == "cellpose":
            raise SystemExit(
                "Erreur : --trials-s1 doit être >= 1 pour la méthode 'cellpose'.\n"
                " La détection Cellpose ne peut être optimisée que si elle est "
                "exécutée (trials_s1 >= 1).")

        folds = spatial_folds(self.arrows, n_folds)
        fold_results = []
        best_f1 = -1.0
        best_cfg = None
        best_s1 = None
        best_s2 = None

        # En mode Cellpose diamètre fixe, la détection est identique pour
        # TOUS les folds (elle ne dépend pas de la répartition train/val).
        # On la fait UNE seule fois ici (~8 min de tiling), puis chaque fold
        # ne refait que S2 (classification, en numpy) + validation (rapide).
        cp_fixed = None
        if self.detection_method == "cellpose" and self.cellpose_diameter:
            p = {
                "s1_detection_method": "cellpose",
                "s1_cellpose_diameter": self.cellpose_diameter,
                "s1_cellpose_gpu": self.cellpose_gpu,
                "s1_cellpose_cellprob": self.cellpose_cellprob,
                "s1_cellpose_flow": self.cellpose_flow,
                "s1_cellpose_white_smooth": self.cellpose_white_smooth,
                "s1_min_area": 20, "s1_max_area": 100000,
                "s1_merge_ratio": 1.6,
                "s1_nucleus_r": 13, "s1_halo_r": 60,
                "s1_white_clip_low": 0.5, "s1_white_clip_high": 99.5,
                "s1_white_gamma": 1.0, "s1_min_circularity": 0.0,
                "s1_det_rel_white": 0.0,
                "s1_local_threshold": False,
                "s1_bg_grid": 10, "s1_bg_floor_frac": 0.3,
            }
            s1_cfg = self._cfg_s1(p)
            cache_path = self._cellpose_cache_path(p)
            from_cache = False
            if cache_path.exists() and not self.no_cache:
                det, cached, s2_feat = self._load_cellpose_cache(cache_path)
                from_cache = True
                print(f"  [S1] {len(det['nuclei'])} noyaux (cache disque)")
            else:
                print(f"\n[S1] Cellpose detection unique (diameter="
                      f"{self.cellpose_diameter})...")
                det = self._detect(s1_cfg)
                print(f"  [S1] {len(det['nuclei'])} noyaux détectés")
                # Libère le CZI uint16 (~3 Go) AVANT le precompute des
                # features : réduit fortement la pression mémoire et
                # accélère le gather numpy (bande passante). Les canaux
                # uint8 ont déjà été copiés dans `cached`, c'est sans risque.
                self._free_czi()

            # ── Recherche de grille du filtre qualité (SANS ré-inférence) ──
            # Le pool brut + features (aire, circularité, intensité relative)
            # est fourni par la détection (ou le cache disque) : chaque
            # combinaison = un masque booléen. Déterministe → identique à la
            # run qui a produit le cache, d'où la cohérence avec s2_feat.
            best_filt = self._optimize_quality_filters(det, self.arrows)
            if best_filt:
                print(f"  [S1][filtre qualité] meilleur combo : "
                      f"min_area>={best_filt['min_area']}, "
                      f"circularité>={best_filt['min_circularity']}, "
                      f"intensité>={best_filt['det_rel_white']}x fond -> "
                      f"F1={best_filt['f1']:.3f} "
                      f"(recall={best_filt['recall']:.3f}, "
                      f"prec={best_filt['prec']:.4f}, "
                      f"n_det={best_filt['n_det']})")
                p["s1_min_area"] = best_filt["min_area"]
                p["s1_min_circularity"] = best_filt["min_circularity"]
                p["s1_det_rel_white"] = best_filt["det_rel_white"]
                s1_cfg.min_area = best_filt["min_area"]
                s1_cfg.min_circularity = best_filt["min_circularity"]
                s1_cfg.det_rel_white = best_filt["det_rel_white"]
                self._apply_pool_filter(det, s1_cfg)
                if from_cache and len(det["nuclei"]) != len(cached["nuclei"]):
                    print(f"  [S1][filtre qualité] WARN: désaccord cache/"
                          f"re-filtrage ({len(cached['nuclei'])} vs "
                          f"{len(det['nuclei'])}) — le cache est peut-être "
                          f"obsolète (relancez avec --no-cache).")
            print(f"  [S1] {len(det['nuclei'])} noyaux après filtre qualité")

            if not from_cache:
                cached = self._build_cached(s1_cfg, det)
                print(f"  [S1] Precompute features radiales "
                      f"({len(det['nuclei'])} noyaux)...")
                t_s2f = time.time()
                s2_feat = self._s2_feature_cache(cached, s1_cfg)
                print(f"       features pretes en {time.time()-t_s2f:.1f}s")
                self._save_cellpose_cache(cache_path, det, cached, s2_feat)
            cp_fixed = {
                "s1_cfg": s1_cfg, "det": det, "cached": cached,
                "s2_feat": s2_feat, "p": p,
            }

        for fi in range(n_folds):
            tf = time.time()
            print(f"\n{'='*64}")
            print(f"  FOLD {fi+1}/{n_folds}")
            print(f"{'='*64}")

            val_idx = set(folds[fi])
            train_idx = [i for i in range(len(self.arrows)) if i not in val_idx]
            train_arrows = [self.arrows[i] for i in train_idx]
            val_arrows = [self.arrows[i] for i in val_idx]

            # -- Stage 1 --
            if cp_fixed is not None:
                # Cellpose déjà détecté (hors boucle) : réutiliser partout.
                s1_cfg = cp_fixed["s1_cfg"]
                det = cp_fixed["det"]
                cached = cp_fixed["cached"]
                s2_feat = cp_fixed["s2_feat"]
                p = cp_fixed["p"]
                sc = detection_score(train_arrows, det["nuclei"],
                                     det["scale_det"], self.tol_px)
                b1 = _FixedTrial(
                    value=sc["recall"],
                    params=p,
                    user_attrs={
                        "recall": sc["recall"],
                        "prec": sc["precision_proxy"],
                        "n_det": sc["n_det"],
                    },
                )
                print(f"  [S1] recall={sc['recall']:.4f}  "
                      f"prec={sc['precision_proxy']:.4f}  "
                      f"n_det={sc['n_det']}")
            elif self.detection_method == "cellpose" and self.cellpose_diameter:
                # Mode Cellpose+diamentre fixe : UNE seule passe de
                # detection (Cellpose est ~70x plus lent que watershed),
                # puis on optimise uniquement la classification (S2).
                print(f"\n  [S1] Cellpose detection unique (diameter="
                      f"{self.cellpose_diameter})...")
                p = {
                    "s1_detection_method": "cellpose",
                    "s1_cellpose_diameter": self.cellpose_diameter,
                    "s1_cellpose_gpu": self.cellpose_gpu,
                    "s1_min_area": 20, "s1_max_area": 100000,
                    "s1_merge_ratio": 1.6,
                    "s1_nucleus_r": 13, "s1_halo_r": 60,
                    "s1_white_clip_low": 0.5, "s1_white_clip_high": 99.5,
                    "s1_white_gamma": 1.0, "s1_min_circularity": 0.0,
                    "s1_local_threshold": False,
                    "s1_bg_grid": 10, "s1_bg_floor_frac": 0.3,
                }
                s1_cfg = self._cfg_s1(p)
                det = self._detect(s1_cfg)
                sc = detection_score(train_arrows, det["nuclei"],
                                     det["scale_det"], self.tol_px)
                b1 = _FixedTrial(
                    value=sc["recall"],
                    params=p,
                    user_attrs={
                        "recall": sc["recall"],
                        "prec": sc["precision_proxy"],
                        "n_det": sc["n_det"],
                    },
                )
                print(f"  [S1] recall={sc['recall']:.4f}  "
                      f"prec={sc['precision_proxy']:.4f}  "
                      f"n_det={sc['n_det']}")
            else:
                print(f"\n  [S1] Detection: {n_trials_s1} essais...")
                study1 = optuna.create_study(
                    direction="maximize",
                    sampler=optuna.samplers.TPESampler(seed=fi * 1000),
                )
                study1.optimize(
                    lambda t: self._obj_s1(t, train_arrows),
                    n_trials=n_trials_s1,
                )
                b1 = study1.best_trial
                print(f"  [S1] BEST: score={b1.value:.4f}  "
                      f"recall={b1.user_attrs['recall']:.4f}"
                      f"  prec={b1.user_attrs['prec']:.4f}  "
                      f"n_det={b1.user_attrs['n_det']}")
                s1_cfg = self._cfg_s1(b1.params)
                det = self._detect(s1_cfg)

            if cp_fixed is None:
                cached = self._build_cached(s1_cfg, det)
            train_matches = associate_arrows_to_nuclei(
                train_arrows, det["nuclei"], det["scale_det"], self.tol_px,
            )
            print(f"         Matched {len(train_matches)}/{len(train_arrows)}"
                  f" fleches -> {len(det['nuclei'])} noyaux")

            # -- Stage 2 -- (features déjà précalculées hors boucle en mode
            # Cellpose fixe ; en mode watershed on les calcule ici, une fois
            # par fold, puis chaque essai évalue les seuils en numpy ~ms.)
            if cp_fixed is None:
                print(f"  [S2] Precompute features radiales "
                      f"({len(det['nuclei'])} noyaux)...")
                t_s2f = time.time()
                s2_feat = self._s2_feature_cache(cached, s1_cfg)
                print(f"       features pretes en {time.time()-t_s2f:.1f}s")

            print(f"\n  [S2] Classification (fast): {n_trials_s2} essais...")
            study2 = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=fi * 1000 + 500),
            )
            study2.optimize(
                lambda t: self._obj_s2(t, cached, s1_cfg, train_arrows,
                                       train_matches, feat=s2_feat),
                n_trials=n_trials_s2,
            )
            b2 = study2.best_trial
            fc = b2.user_attrs.get("f1c", {})
            print(f"  [S2] BEST: macro_F1={b2.value:.4f}  "
                  f"G={fc.get('green',0):.3f}  R={fc.get('red',0):.3f}  "
                  f"B={fc.get('blue',0):.3f}")

            # -- Validation --
            s2_cfg = self._cfg_s2(s1_cfg, b2.params)
            val_matches = associate_arrows_to_nuclei(
                val_arrows, det["nuclei"], det["scale_det"], self.tol_px,
            )
            val_det = detection_score(val_arrows, det["nuclei"],
                                      det["scale_det"], self.tol_px)
            if s2_feat is not None:
                val_macro, vfc = self._fast_s2_score(
                    s2_feat, b2.params, val_arrows, val_matches)
            else:
                val_res = classify_and_render(s2_cfg, cached)
                val_cls = classification_score(val_res["results"], val_arrows,
                                               val_matches)
                vfc = val_cls["f1_per_color"]
                val_macro = val_cls["macro_f1"]
            val_ap = detection_ap_multi_tol(val_arrows, det["nuclei"],
                                            det["scale_det"])
            print(f"\n  [VAL] Detection: recall={val_det['recall']:.4f}"
                  f"  prec={val_det['precision_proxy']:.4f}"
                  f"  F1={val_det['f1']:.4f}")
            print(f"  [VAL] Detection AP@tol{AP_TOLERANCES_PX}: "
                  f"AP={val_ap['ap']:.4f}  "
                  + "  ".join(f"P@{t:.0f}px={val_ap['per_tolerance'][t]['precision']:.4f}"
                              for t in AP_TOLERANCES_PX))
            print(f"  [VAL] Classification: macro_F1={val_macro:.4f}"
                  f"  G={vfc.get('green',0):.3f}  R={vfc.get('red',0):.3f}"
                  f"  B={vfc.get('blue',0):.3f}")
            print(f"  Fold duree: {time.time()-tf:.0f}s")

            val_cls = {"macro_f1": float(val_macro), "f1_per_color": vfc}

            fold_results.append({
                "fold": fi,
                "train_size": len(train_arrows),
                "val_size": len(val_arrows),
                "s1_best_score": float(b1.value),
                "s1_recall": float(b1.user_attrs["recall"]),
                "s1_prec": float(b1.user_attrs["prec"]),
                "s1_params": b1.params,
                "s2_best_f1": float(b2.value),
                "s2_f1_per_color": {k: float(v) for k, v in fc.items()},
                "val_det_f1": float(val_det["f1"]),
                "val_det_recall": float(val_det["recall"]),
                "val_det_prec": float(val_det["precision_proxy"]),
                "val_det_ap": float(val_ap["ap"]),
                "val_det_ap_per_tol": {
                    str(t): val_ap["per_tolerance"][t]["precision"]
                    for t in AP_TOLERANCES_PX},
                "val_cls_macro_f1": float(val_cls["macro_f1"]),
                "val_cls_f1_per_color": {k: float(v) for k, v in vfc.items()},
            })

            if val_cls["macro_f1"] > best_f1:
                best_f1 = val_cls["macro_f1"]
                best_cfg = s2_cfg
                best_s1 = b1.params
                best_s2 = b2.params

        # -- Defaults comparison (single run, fast) --
        print(f"\n{'='*64}")
        print(f"  DEFAULTS COMPARISON")
        print(f"{'='*64}")
        def_cfg = Config()
        def_cfg.czi_path = ""
        def_det = self._detect(def_cfg)
        def_sc = detection_score(self.arrows, def_det["nuclei"],
                                 def_det["scale_det"], self.tol_px)
        print(f"  Detection:  recall={def_sc['recall']:.4f}"
              f"  prec={def_sc['precision_proxy']:.4f}"
              f"  F1={def_sc['f1']:.4f}  n_det={def_sc['n_det']}")
        def_cached = self._build_cached(def_cfg, def_det)
        def_matches = associate_arrows_to_nuclei(
            self.arrows, def_det["nuclei"], def_det["scale_det"], self.tol_px,
        )
        def_res = classify_and_render(def_cfg, def_cached)
        def_cls = classification_score(def_res["results"], self.arrows,
                                       def_matches)
        dfc = def_cls["f1_per_color"]
        print(f"  Classif:    macro_F1={def_cls['macro_f1']:.4f}"
              f"  G={dfc.get('green',0):.3f}  R={dfc.get('red',0):.3f}"
              f"  B={dfc.get('blue',0):.3f}")

        # -- Summary --
        avg_det = np.mean([r["val_det_f1"] for r in fold_results])
        avg_cls = np.mean([r["val_cls_macro_f1"] for r in fold_results])
        print(f"\n{'='*64}")
        print(f"  SUMMARY")
        print(f"{'='*64}")
        print(f"  Avg val detection F1:     {avg_det:.4f}  (default: {def_sc['f1']:.4f})")
        print(f"  Avg val classification F1: {avg_cls:.4f}  (default: {def_cls['macro_f1']:.4f})")
        for r in fold_results:
            vc = r["val_cls_f1_per_color"]
            print(f"    Fold {r['fold']}: det_F1={r['val_det_f1']:.4f}"
                  f"  cls_F1={r['val_cls_macro_f1']:.4f}"
                  f"  G={vc.get('green',0):.3f} R={vc.get('red',0):.3f}"
                  f" B={vc.get('blue',0):.3f}")

        # -- Save preset --
        if out_path is None:
            out_path = str(Path(__file__).resolve().parent / "presets" / "optimized.json")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        preset = dataclasses.asdict(best_cfg)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(preset, f, indent=2, ensure_ascii=False)
        print(f"\n  Preset sauvegarde -> {out}")

        report_path = out.with_suffix(".report.json")
        report = {
            "summary": {
                "avg_val_det_f1": float(avg_det),
                "avg_val_det_ap": float(np.mean(
                    [fr.get("val_det_ap", 0.0) for fr in fold_results])),
                "avg_val_cls_f1": float(avg_cls),
                "n_folds": n_folds,
                "n_trials_s1": n_trials_s1,
                "n_trials_s2": n_trials_s2,
            },
            "defaults": {
                "det_f1": float(def_sc["f1"]),
                "cls_macro_f1": float(def_cls["macro_f1"]),
                "cls_f1_per_color": {k: float(v) for k, v in dfc.items()},
            },
            "folds": fold_results,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        print(f"  Rapport     -> {report_path}")

        return best_cfg, fold_results


# ------------------------------------------------------------------
#  CLI
# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Optimisation bayesienne des seuils rule-based vs fleches GT",
    )
    p.add_argument("xlsx", help="XLSX d'annotations ZEN (fleches)")
    p.add_argument("--czi", default=None,
                   help="CZI correspondant (defaut: meme dossier que xlsx)")
    p.add_argument("--tol-px", type=float, default=40.0,
                   help="Tolerance matching fleche-noyau en px natifs (defaut: 40)")
    p.add_argument("--det-max-dim", type=int, default=8192,
                   help="Max dim pour la detection (defaut: 8192)")
    p.add_argument("--n-folds", type=int, default=4,
                   help="Nombre de plis spatiaux (defaut: 4)")
    p.add_argument("--trials-s1", type=int, default=50,
                   help="Essais Optuna etage 1 (defaut: 50)")
    p.add_argument("--trials-s2", type=int, default=300,
                   help="Essais Optuna etage 2 (defaut: 300)")
    p.add_argument("--out", default=None,
                   help="Chemin du preset JSON de sortie")
    p.add_argument("--detection-method", choices=["watershed", "cellpose"],
                   default="watershed",
                   help="Methode de detection des noyaux (defaut: watershed)")
    p.add_argument("--cellpose-diameter", type=float, default=None,
                   help="Diametre Cellpose (defaut: None = auto).")
    p.add_argument("--cellpose-cpu", action="store_true",
                   help="Forcer Cellpose sur CPU (sinon GPU CUDA exigee)")
    p.add_argument("--cellpose-cellprob", type=float, default=0.0,
                   help="Seuil probabilite de noyau Cellpose (defaut: 0.0). "
                        "Baisser (-3 a -6) detecte plus de noyaux faibles/"
                        "irreguliers et aide a separer les amas fusionnes")
    p.add_argument("--cellpose-flow", type=float, default=0.4,
                   help="Seuil qualite du flux Cellpose (defaut: 0.4)")
    p.add_argument("--cellpose-smooth", type=float, default=0.0,
                   help="Sigma du lissage gaussien du canal blanc avant "
                        "Cellpose (0=desactive; ex. 1.0-2.0 reduit le bruit "
                        "du FD et aide a separer les nuages)")
    p.add_argument("--no-cache", action="store_true",
                   help="Re-detection Cellpose + re-precompute des features "
                        "(ignore le cache disque)")
    p.add_argument("--s1-min-recall", type=float, default=0.95,
                   help="Plancher de rappel de l'objectif S1 (defaut: 0.95). "
                        "L'objectif S1 maximise le F1 de detection ; en "
                        "dessous du plancher, le score est penalise "
                        "quadratiquement pour ne pas sacrifier les vrais "
                        "noyaux au profit de la precision.")
    p.add_argument("--gt-diameter-native", type=float, default=25.0,
                   help="Diametre natif median des noyaux GT en px natifs "
                        "(defaut: 25 = rayon ~12.5 px). Centre la plage de "
                        "recherche du diametre Cellpose sur l'echelle reelle "
                        "des noyaux (px detection = valeur / echelle).")
    args = p.parse_args()

    xlsx_path = str(Path(args.xlsx).resolve())
    czi_path = args.czi
    if czi_path is not None:
        czi_path = str(Path(czi_path).resolve())
    else:
        xlsx_p = Path(xlsx_path)
        for pat in ("*Original.czi", "*.czi"):
            hits = list(xlsx_p.parent.glob(pat))
            if hits:
                czi_path = str(hits[0].resolve())
                break
        if czi_path is None:
            print("ERREUR: aucun CZI trouve a cote du xlsx. Utilisez --czi.")
            sys.exit(1)
    print(f"XLSX  : {xlsx_path}")
    print(f"CZI   : {czi_path}")

    opt = Optimizer(xlsx_path, czi_path, tol_px=args.tol_px,
                    det_max_dim=args.det_max_dim,
                    detection_method=args.detection_method,
                    cellpose_diameter=args.cellpose_diameter,
                    cellpose_gpu=not args.cellpose_cpu,
                    cellpose_cellprob=args.cellpose_cellprob,
                    cellpose_flow=args.cellpose_flow,
                    cellpose_white_smooth=args.cellpose_smooth,
                    s1_min_recall=args.s1_min_recall,
                    gt_diameter_native=args.gt_diameter_native)
    opt.no_cache = args.no_cache
    opt.run(
        n_folds=args.n_folds,
        n_trials_s1=args.trials_s1,
        n_trials_s2=args.trials_s2,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
