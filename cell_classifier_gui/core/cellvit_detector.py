"""
cellvit_detector.py
───────────────────
Détecteur de noyaux CellViT (Hörst et al., *Medical Image Analysis* 2024,
"CellViT: Vision Transformers for precise cell segmentation and
classification") comme MÉTHODE DE DÉTECTION ALTERNATIVE à Cellpose.

Justification (audit SOTA 2026-11-12, cf. AUDIT_SOTA_2026.md) :
  - Le benchmark "Assessment of Cell Nuclei AI Foundation Models in Kidney
    Pathology" (arXiv:2408.06381, Vanderbilt) mesure CellViT à 63.6 % de
    prédictions "good" sur du REIN contre 40.5 % pour Cellpose et 40.2 %
    pour StarDist → n°1 publié pour notre domaine.
  - Poids libres (PanNuke, Apache-2.0) : https://github.com/TIO-Penn/CellViT

Intégration : `detection_method = "cellvit"` (même interface que
_detect_nuclei_cellpose : retourne un pool compatible
apply_detection_quality_filter → filtre qualité et GUI sans changement).

Installation (une fois) :
    pip install git+https://github.com/TIO-Penn/CellViT.git
Poids : CellViT-256 (nuclei PanNuke) — télécharger cellvit_256.pth et
pointer cfg.cellvit_model / cfg.cellvit_checkpoint dessus.

Limites v1 honnêtement documentées :
  - les instances sont extraites par composantes connexes du masque binaire
    (nuclei_binary_map) ; les noyaux TROP collés peuvent être fusionnés
    (la carte hv de HoVer-Net n'est pas exploitée) — acceptable car le
    filtre qualité d'aire/circularité en élimine la majeure partie, et la
    comparaison Cellpose vs CellViT reste significative ;
  - normalisation ImageNet standard du repo CellViT ;
  - le canal blanc DAPI est répliqué sur 3 canaux RGB.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cell_classifier_core import (  # noqa: E402
    Config, build_bg_map, NucleusRecord,
)

# Normalisation ImageNet utilisée par CellViT (repo officiel).
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _lazy_import_cellvit():
    """Import paresseux du package cellvit avec message d'installation clair."""
    try:
        import cellvit  # noqa: F401
        return cellvit
    except ImportError as e:
        raise RuntimeError(
            "detection_method='cellvit' nécessite le package CellViT. "
            "Installation : pip install git+https://github.com/TIO-Penn/"
            "CellViT.git  (et télécharger les poids PanNuke, cf. "
            "cellvit_detector.py docstring). Import error: " + str(e)
        ) from e


def _build_model(checkpoint: str):
    """Construit le modèle CellViT depuis un checkpoint .pth.

    Essaie les classes documentées du repo (CellViT256, CellViT,
    CellViTSAM...) selon le contenu du checkpoint ; lève une erreur
    explicite si aucune n'est disponible.
    """
    import torch
    cv = _lazy_import_cellvit()

    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    arch = None
    if isinstance(ck, dict):
        arch = ck.get("model") or ck.get("arch") or ck.get("architecture")
    candidates = []
    for name in ("CellViT256", "CellViTSAM", "CellViTSAMH", "CellViT",
                 "CellViT384"):
        if hasattr(cv, name):
            candidates.append(getattr(cv, name))
    if arch:
        for name in (str(arch), str(arch).replace("-", "")):
            if hasattr(cv, name):
                candidates.insert(0, getattr(cv, name))
    last_err = None
    for cls in candidates:
        try:
            if isinstance(ck, dict) and "model_state_dict" in ck:
                model = cls(num_classes=4)  # PanNuke: nuclei + tissue head
                model.load_state_dict(ck["model_state_dict"], strict=False)
            else:
                model = cls(num_classes=4)
                if isinstance(ck, dict) and "model_state_dict" in ck:
                    model.load_state_dict(ck["model_state_dict"], strict=False)
            model.eval()
            return model
        except Exception as e:  # essai suivant
            last_err = e
    raise RuntimeError(
        f"Impossible d'initialiser CellViT depuis {checkpoint!r} "
        f"(essaie CellViT256/CellViTSAM/CellViT : {last_err}). "
        "Vérifie que le checkpoint est un modèle CellViT (PanNuke).")


def _infer_binary_masks(model, white_u8: np.ndarray, patch: int = 256,
                        overlap: int = 64, device: str = "cuda",
                        batch_size: int = 8) -> np.ndarray:
    """Inférence glissante → masque binaire noyaux (uint8, 0/1) image entière.

    Chaque patch 3×256×256 (canal blanc répliqué, normalisé ImageNet)
    passe dans le modèle ; on récupère nuclei_binary_map → argmax, et les
    patches sont recombinés en gardant le centre (zone sans recouvrement).
    """
    import torch

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    h, w = white_u8.shape
    step = patch - overlap
    ys = list(range(0, h, step)) or [0]
    xs = list(range(0, w, step)) or [0]
    if ys[-1] + patch < h:
        ys.append(h - patch)
    if xs[-1] + patch < w:
        xs.append(w - patch)

    out = np.zeros((h, w), dtype=np.uint8)
    half = overlap // 2
    mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=dev)
    std = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=dev)

    def _prep(sub: np.ndarray) -> torch.Tensor:
        x = sub.astype(np.float32) / 255.0
        x = np.repeat(x[..., None], 3, axis=-1)          # H,W,3
        x = np.transpose(x, (2, 0, 1))                   # 3,H,W
        t = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        return (t - mean[:, None, None]) / std[:, None, None]

    batch, coords = [], []
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + patch, h), min(x0 + patch, w)
            if y1 - y0 < patch or x1 - x0 < patch:
                pad = np.zeros((patch, patch), dtype=white_u8.dtype)
                sub = white_u8[y0:y1, x0:x1]
                pad[:sub.shape[0], :sub.shape[1]] = sub
                sub = pad
            else:
                sub = white_u8[y0:y1, x0:x1]
            batch.append(_prep(sub))
            coords.append((y0, x0, y1, x1))
            if len(batch) >= batch_size:
                _flush(model, batch, coords, out, half, patch)
                batch, coords = [], []
    if batch:
        _flush(model, batch, coords, out, half, patch)
    return out


def _flush(model, batch, coords, out: np.ndarray, half: int, patch: int):
    """Décodage + recombinaison d'un lot de patches."""
    import torch
    x = torch.stack(batch).to(next(model.parameters()).device)
    y = model(x)
    if isinstance(y, dict):
        nb = y.get("nuclei_binary_map")
        if nb is None:
            raise RuntimeError(
                "Sortie CellViT sans 'nuclei_binary_map' — checkpoint "
                "inattendu (clés : " + ", ".join(y.keys()) + ").")
        if nb.dim() == 4:  # (B,2,256,256) logits fond/noyau
            binm = nb.argmax(1).cpu().numpy()
        else:
            binm = (torch.sigmoid(nb) > 0.5).long().cpu().numpy()
    else:
        raise RuntimeError("Sortie CellViT non-dict : adapter _flush.")
    for b_i, (y0, x0, y1, x1) in enumerate(coords):
        m = binm[b_i]
        # Zone intérieure (sans recouvrement) du patch
        in_y0 = y0 if y0 == 0 else y0 + half
        in_y1 = y1 if y1 == y0 + patch else y1 - half
        in_x0 = x0 if x0 == 0 else x0 + half
        in_x1 = x1 if x1 == x0 + patch else x1 - half
        sy0 = max(0, in_y0 - y0)
        sx0 = max(0, in_x0 - x0)
        sub = m[sy0:sy0 + max(1, in_y1 - in_y0),
                sx0:sx0 + max(1, in_x1 - in_x0)]
        H, W = out.shape
        ey1 = min(in_y1, H)
        ex1 = min(in_x1, W)
        if ey1 > in_y0 and ex1 > in_x0:
            out[in_y0:ey1, in_x0:ex1] = sub[:ey1 - in_y0, :ex1 - in_x0]


def pool_from_masks(masks: np.ndarray, white_u8: np.ndarray, cfg: Config
                    ) -> dict:
    """Construit le pool (nuclei/blobs/feats) depuis un masque d'instances
    — même format que _detect_nuclei_cellpose (compatible filtre qualité).

    masks : int32/int64 image de labels (0 = fond)."""
    import cv2

    n_labels = int(masks.max())
    if n_labels == 0:
        empty = np.zeros(0)
        return {"nuclei": [], "blobs": [],
                "feats": {"area": empty, "circ": empty, "mean_white": empty,
                          "rel_white": empty},
                "rel_grid": 8, "n_ws_split": 0, "median_single": 0.0,
                "n_labels_total": 0, "n_area_dropped": 0}

    flat = masks.ravel()
    nz = np.flatnonzero(flat)
    lbl = flat[nz].astype(np.int64)
    ys, xs = np.unravel_index(nz, masks.shape)

    area = np.bincount(lbl, minlength=n_labels + 1)
    cx_s = np.bincount(lbl, weights=xs.astype(np.float64),
                       minlength=n_labels + 1)
    cy_s = np.bincount(lbl, weights=ys.astype(np.float64),
                       minlength=n_labels + 1)

    # Circularité par périmètre (frontière 4-connexe), identique au cœur.
    m64 = masks.astype(np.int64)
    per = np.zeros(n_labels + 1, dtype=np.float64)
    h, w = masks.shape
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sh = np.pad(m64, 1, constant_values=0)[1 + dy:1 + dy + h,
                                                1 + dx:1 + dx + w].ravel()
        isb = (sh != flat.astype(np.int64)) & (flat > 0)
        per += np.bincount(flat[isb], minlength=n_labels + 1)

    has = area > 0
    circ = np.zeros(n_labels + 1)
    circ[has] = 4.0 * np.pi * area[has] / (per[has] ** 2 + 1e-6)
    mw = np.zeros(n_labels + 1)
    mw[has] = (np.bincount(lbl, weights=white_u8.ravel()[nz].astype(np.float64),
                           minlength=n_labels + 1)[has] / area[has])

    bg8 = build_bg_map(white_u8, 8)
    cx_all = np.zeros(n_labels + 1, dtype=np.int64)
    cy_all = np.zeros(n_labels + 1, dtype=np.int64)
    cx_all[has] = (cx_s[has] / area[has]).astype(np.int64)
    cy_all[has] = (cy_s[has] / area[has]).astype(np.int64)
    np.clip(cx_all, 0, w - 1, out=cx_all)
    np.clip(cy_all, 0, h - 1, out=cy_all)
    rel = np.zeros(n_labels + 1)
    rel[has] = mw[has] / np.maximum(bg8[cy_all[has], cx_all[has]].astype(
        np.float64), 1.0)

    valid = (area >= cfg.min_area) & (area <= cfg.max_area)
    valid[0] = False
    n_drop = int(n_labels) - int(valid.sum())
    lids = np.nonzero(valid)[0]
    a_v = area[lids]
    nuclei: List[NucleusRecord] = [
        (int(cx_s[l] / area[l]), int(cy_s[l] / area[l]), int(a_v[k]),
         max(4, int(np.sqrt(a_v[k] / np.pi))))
        for k, l in enumerate(lids)
    ]
    pool = {
        "nuclei": nuclei,
        "blobs": [(int(l), int(a_v[k]), nuclei[k][0], nuclei[k][1])
                  for k, l in enumerate(lids)],
        "feats": {
            "area": a_v.astype(np.float64),
            "circ": circ[lids],
            "mean_white": mw[lids],
            "rel_white": rel[lids],
        },
        "rel_grid": 8,
        "n_ws_split": 0,
        "median_single": float(np.median(a_v)) if len(a_v) else 0.0,
        "n_labels_total": int(n_labels),
        "n_area_dropped": n_drop,
    }
    return pool


def detect_nuclei_cellvit(white_u8: np.ndarray, cfg: Config,
                          return_pool: bool = False):
    """Point d'entrée aligné sur detect_nuclei : détection CellViT + filtre
    qualité → (nuclei, n_ws_split, blobs, median_single[, n_dropped, pool])."""
    from core.cell_classifier_core import apply_detection_quality_filter

    checkpoint = str(getattr(cfg, "cellvit_checkpoint", "") or "")
    if not checkpoint or not Path(checkpoint).exists():
        raise RuntimeError(
            "cellvit : checkpoint introuvable — renseigner "
            "cfg.cellvit_checkpoint (ex. .../cellvit_256.pth).")
    model = _build_model(checkpoint)
    device = "cuda" if cfg.cellpose_gpu else "cpu"
    binm = _infer_binary_masks(model, white_u8, device=device)
    n_labels, masks = cv2_connected(binm)
    pool = pool_from_masks(masks, white_u8, cfg)
    nuclei, _blobs, _keep = apply_detection_quality_filter(pool, white_u8, cfg)
    n_dropped = int(len(pool["nuclei"]) - len(nuclei))
    if return_pool:
        return (nuclei, pool["n_ws_split"], pool["blobs"],
                pool["median_single"], n_dropped, pool)
    return nuclei, pool["n_ws_split"], pool["blobs"], pool["median_single"]


def cv2_connected(binm: np.ndarray):
    """Composantes connexes du masque binaire → (n_labels, masks int32)."""
    import cv2
    n, masks = cv2.connectedComponents(binm.astype(np.uint8), connectivity=8)
    return n - 1, masks.astype(np.int32)
