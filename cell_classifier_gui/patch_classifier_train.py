"""
patch_classifier_train.py
─────────────────────────
Classifieur de patches (noyaux rein de rat, CZI fluorescence) — classes
mono-label dynamiques : couleurs de flèches GT (Vert / Bleu / Rouge /
Jaune, les trop rares étant exclues par --min-class-count) + classe
Negatif (noyaux détectés non appariés aux flèches GT). La liste finale et
son ORDRE sont figés dans le checkpoint (config["classes"]) et doivent
être réutilisés tels quels en évaluation (--eval-only) — jamais
recalculés depuis le manifeste local.

Le label encode un PATTERN MORPHOLOGIQUE spatial relatif au noyau (halo
périphérique pour Vert, remplissage plein pour Rouge, distribution
asymétrique pour Bleu…), pas une teinte brute. Conformément aux consignes :

  - entrée 4 canaux : RGB composite + canal MASQUE binaire du noyau
    (disque centré, rayon = r_est du manifeste ; approximation documentée
    du masque de segmentation). Le canal est adapté au backbone pré-entraîné
    par moyennage des poids RGB (fait nativement par timm via in_chans=4) ;
  - features "handcrafted" (ratio intra-noyau/anneau pour G et R,
    non-uniformité angulaire du BLEU : profil 12 secteurs, CV = std/mean,
    invariant en rotation) concaténées avant la tête ;
  - augmentations sûres uniquement : D4 (flips + rotations 90°),
    léger jitter luminosité/contraste, léger bruit gaussien. Pas de flou,
    pas de hue/saturation ;
  - split stratifié sur (classe × matched) 70/15/15, sans fuite ;
  - pondération : classes équilibrées (poids inverses) + poids réduit pour
    les patches matched=0 (_tip, localisation moins fiable) ;
  - fine-tuning en 2 phases : tête seule puis dégel complet discriminatif
    (backbone 1e-5, tête 1e-4), AdamW + cosine, early stopping sur le F1
    macro de validation ;
  - rapport final séparé matched=1 / matched=0 + matrice de confusion.

Usage :
    python patch_classifier_train.py <db_dir> [--out DIR] [--model resnet18]
        [--img-size 224] [--epochs 40] [--no-mask] ...

Sorties (défaut <db>/../clf_out) :
    config.json, split.csv, history.json, curves.png,
    confusion_matrix.png, test_report.txt, metrics.json, best_model.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# "Negatif" = noyau détecté sans flèche GT (pas de marquage) ; permet au
# modèle de prédire l'absence de label au lieu de forcer Vert/Bleu/Rouge.
CLASS_NAMES = ["Bleu", "Jaune", "Negatif", "Rouge", "Vert"]   # ordre fixe = mapping


def seed_everything(seed: int) -> None:
    """Fixe le seed partout pour reproductibilité GPU/CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Audit P2-7 (18/11/2026) : mode déterministe PyTorch
    # (sinon, runs GPU non reproductibles malgré --seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────────────────────────

def load_manifest(db_dir: Path) -> List[dict]:
    mf = db_dir.parent / "db_manifest.csv"
    if not mf.exists():
        raise FileNotFoundError(f"Manifeste introuvable : {mf}")
    rows: List[dict] = []
    with open(mf, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = db_dir / r["file"]
            if not p.exists():
                continue
            rows.append({
                "path": p,
                "label": r["label"],
                "matched": int(r["matched"]),
                "r_est": float(r["nuc_r_est"]) if r.get("nuc_r_est") else None,
            })
    if not rows:
        raise ValueError("Manifeste vide ou fichiers absents.")
    return rows


def apply_d4(rgb: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Une transformation aléatoire du groupe D4 (flips + rotations 90°),
    appliquée IDENTIQUEMENT à l'image et au masque."""
    k = random.randint(0, 3)
    rgb = np.rot90(rgb, k)
    mask = np.rot90(mask, k)
    if random.random() < 0.5:
        rgb = np.flip(rgb, axis=1)
        mask = np.flip(mask, axis=1)
    return np.ascontiguousarray(rgb), np.ascontiguousarray(mask)


def photometric_aug(rgb01: np.ndarray) -> np.ndarray:
    """Jitter luminosité/contraste léger + bruit gaussien léger (pas de
    flou, pas de hue/saturation : le marqueur doit rester fiable)."""
    c = random.uniform(0.85, 1.15)
    b = random.uniform(-0.08, 0.08)
    out = rgb01 * c + b
    out += np.random.normal(0.0, random.uniform(0.0, 0.02), out.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def handcrafted_features(rgb01: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """3 features géométriques peu bruitées (consignes §masque) :

      f0 : ratio intensité intra-noyau / anneau périphérique — canal VERT
           (halo vert -> anneau >> centre, creux noir si on ôte le noyau) ;
      f1 : idem canal ROUGE (remplissage plein -> centre ≳ anneau) ;
      f2 : NON-UNIFORMITÉ ANGULAIRE du BLEU dans l'anneau : profil
           d'intensité moyenne sur N secteurs autour du noyau, mesuré par
           son coefficient de variation std/mean — INVARIANT EN ROTATION
           (une asymétrie diagonale est détectée quelle que soit
           l'orientation du patch, contrairement à un simple flip G/D).
    """
    eps = 1e-6
    ys, xs = np.nonzero(mask > 0.5)
    h, w = mask.shape
    if len(ys) == 0:
        return np.zeros(3, dtype=np.float32)
    cy, cx = ys.mean(), xs.mean()
    r = max(float(np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2).mean()), 1.0)

    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ring = (d <= 2.2 * r) & ~(mask > 0.5)

    # rgb01 est en ordre RGB (conversion BGR->RGB faite au chargement) :
    # rouge AE1 = ch0, vert AQP2 = ch1, bleu = ch2.
    g, rch, bch = rgb01[..., 1], rgb01[..., 0], rgb01[..., 2]
    f_green = (g[mask > 0.5].mean() + eps) / (g[ring].mean() + eps) if ring.any() else 1.0
    f_red = (rch[mask > 0.5].mean() + eps) / (rch[ring].mean() + eps) if ring.any() else 1.0

    if ring.any():
        # Profil angulaire : 12 secteurs, intensité moyenne du bleu chacun,
        # non-uniformité = coefficient de variation (invariant en rotation).
        n_sec = 12
        ang = np.arctan2(yy[ring] - cy, xx[ring] - cx)
        sec = ((ang + np.pi) / (2.0 * np.pi) * n_sec).astype(np.int64) % n_sec
        counts = np.bincount(sec, minlength=n_sec).astype(np.float64)
        sums = np.bincount(sec, weights=bch[ring], minlength=n_sec)
        valid = counts > 0
        prof = sums[valid] / counts[valid]
        f_asym = float(prof.std() / (prof.mean() + eps))
    else:
        f_asym = 0.0

    return np.array([
        np.clip(math.log1p(f_green), 0.0, 3.0),
        np.clip(math.log1p(f_red), 0.0, 3.0),
        np.clip(f_asym, 0.0, 2.0),
    ], dtype=np.float32)


class PatchDataset(Dataset):
    """Patches GT -> tenseurs (image 4 canaux, features, label).

    Le masque du noyau est reconstruit à la volée depuis le manifeste :
    disque de rayon r_est centré (matched=1) ; rayon médian approximatif
    pour les _tip (matched=0, masque NON fiable — signalé par le flag).
    """

    def __init__(self, rows: List[dict], img_size: int, train: bool,
                 use_mask: bool, median_r: float):
        self.rows = rows
        self.img_size = img_size
        self.train = train
        self.use_mask = use_mask
        self.median_r = median_r
        self.scale = img_size / 128.0          # les patches font 128 px natifs

    def __len__(self) -> int:
        return len(self.rows)

    def _mask(self, row: dict) -> np.ndarray:
        s = self.img_size
        m = np.zeros((s, s), dtype=np.float32)
        if self.use_mask:
            r_est = row["r_est"] if row["r_est"] is not None else self.median_r
            cv2.circle(m, (s // 2, s // 2),
                       max(2, int(round(r_est * self.scale))), 1.0, -1)
        return m

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        bgr = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Lecture impossible : {row['path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (self.img_size, self.img_size):
            rgb = cv2.resize(rgb, (self.img_size, self.img_size),
                             interpolation=cv2.INTER_LINEAR)
        rgb01 = rgb.astype(np.float32) / 255.0
        mask = self._mask(row)

        if self.train:
            rgb01, mask = apply_d4(rgb01, mask)
            rgb01 = photometric_aug(rgb01)

        feats = handcrafted_features(rgb01, mask)

        rgb_n = (rgb01 - np.array(IMAGENET_MEAN, dtype=np.float32)) \
            / np.array(IMAGENET_STD, dtype=np.float32)
        chans = [np.ascontiguousarray(rgb_n.transpose(2, 0, 1))]
        if self.use_mask:
            # Même échelle que le RGB normalisé (~[-2, 2]) : un masque binaire
            # brut 0/1 aurait une contribution effective réduite dans conv1.
            chans.append(((mask * 2.0 - 1.0))[None, :, :])
        img = np.concatenate(chans, axis=0)

        return {
            "img": torch.from_numpy(img),
            "hand": torch.from_numpy(feats),
            "label": CLASS_NAMES.index(row["label"]),
            "matched": row["matched"],
            "path": str(row["path"]),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  MODÈLE
# ─────────────────────────────────────────────────────────────────────────────

class PatchNet(nn.Module):
    """Backbone timm pré-entraîné (features pooled) + concat des 3 features
    handcrafted + tête linéaire. in_chans=4 -> timm adapte lui-même les
    poids RGB pré-entraînés vers 4 canaux."""

    def __init__(self, backbone: str = "resnet18", n_classes: int = 4,
                 use_mask: bool = True, dropout: float = 0.2):
        super().__init__()
        self.feat = timm.create_model(
            backbone, pretrained=True, num_classes=0,
            in_chans=4 if use_mask else 3,
        )
        fd = self.feat.num_features
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(fd + 3, n_classes))

    def forward(self, img: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.feat(img), hand], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
#  SPLIT STRATIFIÉ (classe × matched)
# ─────────────────────────────────────────────────────────────────────────────

def stratified_split(rows: List[dict], seed: int, val_frac: float,
                     test_frac: float) -> Tuple[List[int], List[int], List[int]]:
    """70/15/15 stratifié sur (label × matched). Les strates trop petites
    (<3, ex. Jaune) partent dans le train pour permettre la stratification.
    
    Audit P0-3 (18/11/2026) : protection contre les splits qui échouent
    avec train_test_split sur des strates vides ou de taille 1.
    """
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(rows))
    strata = np.array([f"{r['label']}|{r['matched']}" for r in rows])
    sizes = {s: int((strata == s).sum()) for s in set(strata)}

    solo = idx_all[np.array([sizes[s] < 3 for s in strata])]
    rest = idx_all[np.array([sizes[s] >= 3 for s in strata])]
    key_rest = strata[rest]

    if len(rest) == 0:
        # Toutes les strates sont "solo" : tout en train
        train_idx = idx_all.tolist()
        print("Split : Toutes les strates sont petites (< 3) -> tout en train")
        return train_idx, [], []
    
    if len(np.unique(key_rest)) < 2:
        # Une seule strate restante -> pas de stratification possible
        tr = list(rest)
        tmp = []
    else:
        tr, tmp = train_test_split(rest, test_size=val_frac + test_frac,
                                   random_state=seed, stratify=key_rest)
        if len(tmp) == 0:
            # Pas de mélange possible -> tout en train
            tr = list(rest)
    
    if len(tr) == 0:
        tr = list(rest)
    
    rel = test_frac / (val_frac + test_frac) if val_frac + test_frac > 0 else 0.5
    if len(tmp) >= 2:
        va, te = train_test_split(tmp, test_size=rel, random_state=seed,
                                  stratify=strata[tmp])
        if len(va) == 0 or len(te) == 0:
            # Stratification impossible -> répartir équitablement
            va, te = np.array_split(tmp, 2) if len(tmp) >= 2 else ([tmp[0]] if tmp else [], tmp[1:] if len(tmp) > 1 else [])
    else:
        va = [] if len(tmp) == 0 else list(tmp)
        te = []
    
    train_idx = np.sort(np.concatenate([tr, solo])).tolist()
    print("Split :", {"train": len(train_idx), "val": len(va), "test": len(te)})
    for name, ids in (("train", train_idx), ("val", va.tolist()), ("test", te.tolist())):
        cnt: Dict[str, int] = {}
        for i in ids:
            k = f"{rows[i]['label']}/m{rows[i]['matched']}"
            cnt[k] = cnt.get(k, 0) + 1
        print(f"  {name:<5}: " + ", ".join(f"{k}={v}" for k, v in sorted(cnt.items())))
    return train_idx, va.tolist(), te.tolist()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRAÎNEMENT / ÉVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model: PatchNet, loader: DataLoader, device: torch.device
             ) -> Dict[str, np.ndarray]:
    """Évalue le modèle sur un DataLoader."""
    model.eval()
    preds, labels, matcheds, paths, probs = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            img = batch["img"].to(device, non_blocking=True)
            hand = batch["hand"].to(device, non_blocking=True)
            logits = model(img, hand)
            preds.append(logits.argmax(1).cpu().numpy())
            # Probabilités softmax : nécessaires au balayage du seuil de
            # rejet (calibration PR du max-softmax, cf. audit R4).
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch["label"].numpy())
            matcheds.append(batch["matched"].numpy())
            paths.extend(batch["path"])
    # Audit P1-6 (18/11/2026) : protéger contre DataLoader vide
    # (split dégénéré, images manquantes, etc.)
    if not preds:
        return {
            "pred": np.empty((0,), dtype=np.int64),
            "label": np.empty((0,), dtype=np.int64),
            "matched": np.empty((0,), dtype=np.int64),
            "path": [],
            "proba": np.empty((0, 0), dtype=np.float32),
        }
    return {"pred": np.concatenate(preds), "label": np.concatenate(labels),
            "matched": np.concatenate(matcheds), "path": paths,
            "proba": np.concatenate(probs)}


def compute_loss(model: PatchNet, batch: dict, device: torch.device,
                 ce: nn.CrossEntropyLoss, tip_weight: float
                 ) -> Tuple[torch.Tensor, int]:
    img = batch["img"].to(device, non_blocking=True)
    hand = batch["hand"].to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)
    w = torch.where(batch["matched"].to(device) == 1,
                    torch.tensor(1.0, device=device),
                    torch.tensor(tip_weight, device=device))
    per_sample = ce(model(img, hand), y)
    return (per_sample * w).sum() / w.sum(), int(len(y))


@torch.no_grad()
def metrics_by_group(y: np.ndarray, p: np.ndarray, m: np.ndarray
                     ) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for name, sel in (("all", np.ones_like(m, dtype=bool)),
                      ("matched1", m == 1), ("matched0", m == 0)):
        if sel.sum() == 0:
            out[name] = {"n": 0}
            continue
        out[name] = {
            "n": int(sel.sum()),
            "acc": float(accuracy_score(y[sel], p[sel])),
            "f1_macro": float(f1_score(y[sel], p[sel], average="macro")),
            "f1_weighted": float(f1_score(y[sel], p[sel], average="weighted")),
        }
    return out


def rejection_threshold_sweep(proba: np.ndarray, label: np.ndarray,
                              neg_idx: Optional[int],
                              thresholds: Optional[np.ndarray] = None
                              ) -> dict:
    """Balayage du seuil de rejet CNN (calibration PR du max-softmax).

    Pour chaque seuil t : un patch dont la probabilité maximale est < t
    est « non-classé » (rejeté) ; les métriques sont calculées sur les
    classes de SIGNAL uniquement (tout sauf « Negatif ») : c'est la même
    sémantique que la GUI (comptage Vert/Rouge/Bleu).

    Retourne {"table": [{...} par seuil], "best": {...}, "signal_classes":
    [...]} avec par seuil : f1_macro_signal, recall_signal, n_classified,
    n_rejected.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    maxp = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    signal_classes = [i for i in range(len(CLASS_NAMES)) if i != neg_idx]
    table = []
    for t in thresholds:
        keep = maxp >= t
        p_adj = np.where(keep, pred, -1)
        tp = fp = fn = 0
        for c in signal_classes:
            tp += int(((p_adj == c) & (label == c)).sum())
            fp += int(((p_adj == c) & (label != c)).sum())
            fn += int(((label == c) & (p_adj != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        table.append({
            "threshold": float(t),
            "precision": float(prec), "recall": float(rec),
            "f1_signal": float(f1),
            "n_classified": int(keep.sum()),
            "n_rejected": int((~keep).sum()),
        })
    best = max(table, key=lambda r: r["f1_signal"])
    return {"table": table, "best": best,
            "signal_classes": [CLASS_NAMES[i] for i in signal_classes]}


def write_rejection_sweep(rep: dict, out_dir: Path, tag: str) -> None:
    """Écrit le rapport du balayage (JSON + impression console)."""
    path = out_dir / f"rejection_threshold_sweep_{tag}.json"
    path.write_text(json.dumps(rep, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    b = rep["best"]
    print(f"  [seuil rejet {tag}] optimal t={b['threshold']:.2f} -> "
          f"F1 signal={b['f1_signal']:.3f} (P={b['precision']:.3f}, "
          f"R={b['recall']:.3f}, classés={b['n_classified']}, "
          f"rejetés={b['n_rejected']})")
    print(f"      classes de signal : {rep['signal_classes']}")
    print(f"      rapport complet -> {path.name}")


def save_curves(history: List[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", label="train loss")
    ax1.plot(ep, [h["val_loss"] for h in history], "s-", label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_f1_macro"] for h in history], "^--", color="tab:green",
             label="val F1 macro")
    ax2.axhline(1.0, ls=":", lw=0.5, c="gray")
    ax2.set_ylabel("F1 macro")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right")
    ax1.set_title("Courbes d'apprentissage")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_confusion(y: np.ndarray, p: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y, p, labels=range(len(CLASS_NAMES)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.0%}",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", size=9)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("prédit")
    ax.set_ylabel("réel")
    ax.set_title("Matrice de confusion (test, normalisée par ligne)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Classifieur de patches GT 4 couleurs")
    ap.add_argument("db_dir", help="Dossier db (classes Vert/Bleu/Rouge/Jaune)")
    ap.add_argument("--out", default=None, help="Dossier de sortie (défaut <db>/../clf_out)")
    ap.add_argument("--model", default="resnet18",
                    help="Backbone timm (resnet18, efficientnet_b0, …)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--no-mask", action="store_true",
                    help="Retire le canal masque (entrée 3 canaux)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--epochs-head", type=int, default=5,
                    help="Phase A : tête seule gelée")
    ap.add_argument("--epochs", type=int, default=40,
                    help="Phase B : dégel complet (max)")
    ap.add_argument("--patience", type=int, default=7,
                    help="Early stopping (F1 macro val)")
    ap.add_argument("--lr-head-a", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tip-weight", type=float, default=0.6,
                    help="Poids loss des patches matched=0")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-class-count", type=int, default=2,
                    help="Exclut du train les classes avec moins de N "
                         "patches (ex. Jaune = 1 : non apprenable/évaluable)")
    ap.add_argument("--eval-only", metavar="CKPT", default=None,
                    help="Évalue seulement un checkpoint sur le split test")
    args = ap.parse_args(argv)

    t0 = time.time()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db_dir = Path(args.db_dir).resolve()
    out_dir = Path(args.out) if args.out else db_dir.parent / "clf_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    use_mask = not args.no_mask

    # ── Mapping classe -> indice ─────────────────────────────────────────
    # En mode --eval-only il DOIT venir du checkpoint d'entraînement
    # (config["classes"]) : le recalculer depuis le db_dir local peut donner
    # un ordre alphabétique différent -> labels swappés SILENCIEUSEMENT
    # (load_state_dict ne compare que les formes), ou une taille de tête
    # erronée si le db_dir d'eval n'a pas les mêmes classes.
    ck = None
    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device,
                        weights_only=False)
        ck_cfg = dict(ck.get("config") or {})
        ck_classes = list(ck_cfg.get("classes") or [])
        if not ck_classes:
            raise ValueError(
                f"{args.eval_only} : checkpoint sans config['classes'] — "
                "impossible de garantir le mapping classe->indice.")
        CLASS_NAMES[:] = ck_classes

    rows = load_manifest(db_dir)

    # Exclusion des classes trop rares (ex. Jaune = 1 patch) : non
    # apprenables et non évaluables, elles polluent la pondération et le
    # F1 macro. Décision AVANT le split -> n'affectent ni train ni métriques.
    label_counts: Dict[str, int] = {}
    for r in rows:
        label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1
    kept_classes = [c for c in sorted(label_counts)
                    if label_counts[c] >= args.min_class_count]
    dropped = {c: n for c, n in sorted(label_counts.items())
               if n < args.min_class_count}
    if dropped:
        print(f"Classes exclues (<{args.min_class_count} patches) : {dropped}")
        rows = [r for r in rows if r["label"] in kept_classes]

    if args.eval_only:
        unknown = sorted({r["label"] for r in rows} - set(CLASS_NAMES))
        if unknown:
            raise ValueError(
                "Labels présents dans le manifeste d'eval mais absents du "
                f"checkpoint {args.eval_only} : {unknown}. Classes du "
                f"checkpoint : {CLASS_NAMES}. Utiliser le db_dir du "
                "training ou ré-entraîner.")
        mism = []
        if bool(ck_cfg.get("use_mask")) != use_mask:
            mism.append(f"use_mask checkpoint={ck_cfg.get('use_mask')} vs "
                        f"--no-mask={not use_mask}")
        if str(ck_cfg.get("model", args.model)) != str(args.model):
            mism.append(f"backbone checkpoint={ck_cfg.get('model')} vs "
                        f"--model={args.model}")
        if mism:
            raise ValueError(
                "Checkpoint incompatible avec les arguments : "
                + "; ".join(mism))
        if ck_cfg.get("img_size") != args.img_size:
            print(f"ATTENTION img_size checkpoint={ck_cfg.get('img_size')} "
                  f"vs --img-size={args.img_size}")
    else:
        CLASS_NAMES[:] = kept_classes
        # Garde-fou déséquilibre : le plafond de poids (10.0) ne compense
        # qu'un ratio x10 ; au-delà (ex. négatifs non sous-échantillonnés),
        # prévenir l'utilisateur plutôt que laisser un biais invisible.
        # Audit P2-2 (18/11/2026) : protéger max/min sur séquence vide
        if kept_classes:
            n_maxc = max(label_counts[c] for c in kept_classes)
            n_minc = min(label_counts[c] for c in kept_classes)
            if n_minc > 0 and n_maxc / n_minc > 10.0:
                print(f"ATTENTION déséquilibre x{n_maxc / n_minc:.1f} entre "
                      f"classes gardées (max={n_maxc}, min={n_minc}) > plafont "
                      "de poids 10.0 : la loss ne compensera pas tout — "
                      "sous-échantillonner la classe dominante en amont "
                      "(extract_dataset --negatives N).")
        else:
            print(f"ATTENTION : aucune classe gardée après filtrage <{args.min_class_count}")
            if not args.eval_only:
                raise SystemExit(
                    f"Toutes les classes ont été exclues (<{args.min_class_count} patches). "
                    "Utilisez --eval-only avec un checkpoint ou baissez --min-class-count.")

    # Audit P1-7 (18/11/2026) : protéger np.median contre liste vide
    radii = [r["r_est"] for r in rows if r.get("r_est") is not None]
    if radii:
        median_r = float(np.median(radii))
    else:
        median_r = 64.0  # valeur par défaut raisonnable (PATCH_SIZE/2)
        if rows:
            print("ATTENTION : aucun rayon valide → médiane par défaut = 64.0")
    if args.eval_only and ck_cfg.get("median_r"):
        # Le masque doit être reconstruit avec le MÊME rayon de référence
        # qu'à l'entraînement, sinon échelle du canal 4 décalée.
        median_r = float(ck_cfg["median_r"])
    train_i, val_i, test_i = stratified_split(rows, args.seed, 0.15, 0.15)

    mk = lambda ids, tr: PatchDataset([rows[i] for i in ids], args.img_size,
                                      tr, use_mask, median_r)
    dl_train = DataLoader(mk(train_i, True), batch_size=args.batch_size,
                          shuffle=True, num_workers=args.workers,
                          pin_memory=device.type == "cuda", drop_last=False)
    dl_val = DataLoader(mk(val_i, False), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    dl_test = DataLoader(mk(test_i, False), batch_size=args.batch_size,
                         num_workers=args.workers, pin_memory=device.type == "cuda")

    model = PatchNet(args.model, len(CLASS_NAMES), use_mask,
                     dropout=args.dropout).to(device)

    # Split + hyperparamètres journalisés (reproductibilité)
    cfg = vars(args).copy()
    cfg.update({"db_dir": str(db_dir), "device": str(device),
                "class_names": CLASS_NAMES, "median_r": median_r,
                "use_mask": use_mask,
                "n_total": len(rows),
                "split": {"train": len(train_i), "val": len(val_i),
                          "test": len(test_i)}})
    (out_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "split"])
        for split_name, ids in (("train", train_i), ("val", val_i), ("test", test_i)):
            for i in ids:
                w.writerow([str(Path(rows[i]["path"]).relative_to(db_dir)), split_name])

    if args.eval_only:
        model.load_state_dict(ck["model"])
        ev = evaluate(model, dl_test, device)
        _write_reports(ev, None, out_dir, "eval_only")
        # Balayage du seuil de rejet (calibration PR max-softmax) sur le
        # split test : recommande le seuil optimal pour la GUI.
        neg_idx = (CLASS_NAMES.index("Negatif")
                   if "Negatif" in CLASS_NAMES else None)
        if neg_idx is not None:
            write_rejection_sweep(
                rejection_threshold_sweep(ev["proba"], ev["label"], neg_idx),
                out_dir, "eval_only")
        print(f"Rapport eval-only -> {out_dir}")
        return 0

    # Pondération classes : formule "balanced" sklearn n/(k·freq) — moyenne
    # pondérée ≈ 1 donc échelle de loss/gradients préservée — plafonnée
    # car une classe quasi vide (Jaune = 1 patch) sinon domine tout.
    #
    # EXCEPTION « Negatif » : la classe négative concentre l'essentiel des
    # patches (99.8 % des noyaux d'une image sont négatifs) ; le poids
    # "balanced" (~0.2-0.5) ne la DÉSORBERAIT pas assez et surtout son
    # volume écraserait le gradient des classes de signal. Elle reçoit un
    # poids FIXE 1.0 et est exclue du calcul balanced (cf. audit R4 /
    # EXPERTISE_REPORT §5.3 : stabilisation du Vert).
    y_tr = np.array([CLASS_NAMES.index(rows[i]["label"]) for i in train_i])
    neg_idx_w = (CLASS_NAMES.index("Negatif")
                 if "Negatif" in CLASS_NAMES else None)
    sig_mask = np.ones(len(CLASS_NAMES), dtype=bool)
    if neg_idx_w is not None:
        sig_mask[neg_idx_w] = False
    n_sig = len(y_tr) - int((y_tr == neg_idx_w).sum()) if neg_idx_w is not None \
        else len(y_tr)
    k_sig = max(1, int(sig_mask.sum()))
    freq = np.bincount(y_tr, minlength=len(CLASS_NAMES)).astype(np.float64)
    cw_np = np.ones(len(CLASS_NAMES), dtype=np.float64)
    if n_sig > 0:
        # "balanced" calculé sur les classes de SIGNAL seules : les poids
        # compensent le déséquilibre ENTRE signaux, sans impliquer Negatif.
        sig_freq = freq[sig_mask]
        cw_sig = n_sig / (k_sig * np.maximum(sig_freq, 1))
        cw_np[sig_mask] = np.minimum(cw_sig, 10.0)
    # Negatif (si présent) : poids fixe 1.0 (déjà positionné ci-dessus).
    cw = torch.tensor(cw_np, dtype=torch.float32)
    if args.no_class_weights:
        cw = torch.ones_like(cw)
    print("Poids de classes :", dict(zip(CLASS_NAMES, cw.tolist())))
    ce = nn.CrossEntropyLoss(weight=cw.to(device), reduction="none")

    def head_params(m: nn.Module):
        return m.head.parameters()

    def backbone_params(m: nn.Module):
        return m.feat.parameters()

    history: List[dict] = []
    best_f1, best_state = -1.0, copy.deepcopy(model.state_dict())

    # ── Phase A : tête seule (backbone gelé) ──────────────────────────────
    for p in backbone_params(model):
        p.requires_grad_(False)
    opt = torch.optim.AdamW(head_params(model), lr=args.lr_head_a,
                            weight_decay=args.weight_decay)
    print(f"\n── Phase A : tête seule ({args.epochs_head} epochs, "
          f"lr={args.lr_head_a}) ──")

    # ── Phase B : dégel complet discriminatif ─────────────────────────────
    def unfreeze_and_rebuild(epoch_offset: int, n_epochs: int):
        for p in backbone_params(model):
            p.requires_grad_(True)
        opt = torch.optim.AdamW([
            {"params": list(backbone_params(model)), "lr": args.lr_backbone},
            {"params": list(head_params(model)), "lr": args.lr_head},
        ], weight_decay=args.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
        return opt, sch, epoch_offset

    bad_epochs = 0
    phase_b_started = False
    global_epoch = 0
    total_epochs = args.epochs_head + args.epochs
    while global_epoch < total_epochs:
        phase_b_needed = global_epoch >= args.epochs_head
        if phase_b_needed and not phase_b_started:
            opt, sch, _ = unfreeze_and_rebuild(global_epoch, args.epochs)
            phase_b_started = True
            # Nouveau budget de patience : bad_epochs accumulés pendant la
            # Phase A (backbone gelé, progression souvent lente) ne doivent
            # pas amputer celui de la Phase B, sinon arrêt prématuré juste
            # après le dégel.
            bad_epochs = 0
            print(f"\n── Phase B : backbone dégagé (lr bb={args.lr_backbone}, "
                  f"lr tête={args.lr_head}) ──")

        model.train()
        tr_loss, n_seen = 0.0, 0
        for batch in dl_train:
            loss, n = compute_loss(model, batch, device, ce, args.tip_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * n
            n_seen += n
        if phase_b_started:
            sch.step()

        ev_val = evaluate(model, dl_val, device)
        val_loss = _masked_loss(model, dl_val, device, ce, args.tip_weight)
        mm = metrics_by_group(ev_val["label"], ev_val["pred"], ev_val["matched"])
        rec = {"epoch": global_epoch,
               "train_loss": tr_loss / max(n_seen, 1),
               "val_loss": val_loss,
               "val_f1_macro": mm["all"]["f1_macro"],
               "val_acc": mm["all"]["acc"],
               "val_f1_matched1": mm["matched1"].get("f1_macro"),
               "val_f1_matched0": mm["matched0"].get("f1_macro")}
        history.append(rec)
        star = ""
        if rec["val_f1_macro"] > best_f1:
            best_f1 = rec["val_f1_macro"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            star = "  <- best"
        else:
            bad_epochs += 1
        print(f"[{global_epoch:02d}] train {rec['train_loss']:.3f} | "
              f"val {rec['val_loss']:.3f} | F1m {rec['val_f1_macro']:.3f} "
              f"(m1={rec['val_f1_matched1']} m0={rec['val_f1_matched0']}){star}")
        global_epoch += 1

        stop = (phase_b_started and bad_epochs >= args.patience)
        if stop:
            print(f"Early stopping (patience {args.patience}).")
            break
        if not phase_b_started and global_epoch >= args.epochs_head:
            continue

    model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(),
                "config": {"backbone": args.model, "img_size": args.img_size,
                           "use_mask": use_mask, "classes": CLASS_NAMES}},
               out_dir / "best_model.pt")
    print(f"\nMeilleur checkpoint (val F1 macro {best_f1:.3f}) -> "
          f"{out_dir / 'best_model.pt'}")

    # Évaluation finale sur test avec le meilleur checkpoint
    ev_test = evaluate(model, dl_test, device)
    _write_reports(ev_test, history=history, out_dir=out_dir, tag="test")
    # Balayage du seuil de rejet sur le split test (idem eval-only).
    neg_idx = (CLASS_NAMES.index("Negatif")
               if "Negatif" in CLASS_NAMES else None)
    if neg_idx is not None:
        write_rejection_sweep(
            rejection_threshold_sweep(ev_test["proba"], ev_test["label"],
                                      neg_idx),
            out_dir, "test")
    save_curves(history, out_dir / "curves.png")
    save_confusion(ev_test["label"], ev_test["pred"],
                   out_dir / "confusion_matrix.png")
    (out_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")

    print(f"\nTerminé en {time.time() - t0:.0f}s — sorties dans {out_dir}")
    return 0


def _masked_loss(model: PatchNet, loader: DataLoader, device: torch.device,
                 ce: nn.CrossEntropyLoss, tip_weight: float) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            loss, k = compute_loss(model, batch, device, ce, tip_weight)
            tot += float(loss) * k
            n += k
    return tot / max(n, 1)


def _write_reports(ev: Dict[str, np.ndarray], history: Optional[List[dict]],
                   out_dir: Path, tag: str) -> None:
    y, p, m = ev["label"], ev["pred"], ev["matched"]
    labels = list(range(len(CLASS_NAMES)))
    lines: List[str] = []
    lines.append(f"=== Rapport {tag} ({len(y)} patches) ===\n")
    lines.append(classification_report(
        y, p, labels=labels, target_names=CLASS_NAMES, digits=3,
        zero_division=0))
    for name, sel in (("matched=1 (centrés noyau)", m == 1),
                      ("matched=0 (_tip)", m == 0)):
        if sel.sum():
            lines.append(f"\n--- {name} ({int(sel.sum())}) ---")
            lines.append(classification_report(
                y[sel], p[sel], labels=labels, target_names=CLASS_NAMES,
                digits=3, zero_division=0))
    rep = "\n".join(lines)
    (out_dir / f"{tag}_report.txt").write_text(rep, encoding="utf-8")
    print(rep)
    mm = metrics_by_group(y, p, m)
    (out_dir / "metrics.json").write_text(
        json.dumps(mm, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
