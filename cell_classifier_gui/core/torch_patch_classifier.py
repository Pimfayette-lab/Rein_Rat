"""Classifieur CNN par patches (ResNet18 fine-tuné) pour la GUI.

Remplace le Random Forest (MLClassifier) dans le flux principal : charge un
checkpoint produit par patch_classifier_train.py (best_model.pt), reconstruit
à la volée les entrées du modèle autour de chaque noyau détecté puis infère
par lots.

Recette des patches (IDENTIQUE à l'entraînement) : fenêtre 128 px NATIFS
centrée sur le noyau (padding noir hors image), canaux bruts du CZI
normalisés par percentiles globaux [0.5, 99.5], composite 0.6/0.6/0.6 +
0.4 blanc, redimensionné à img_size, canal masque (disque de rayon r_est
mis à l'échelle, *2-1), 3 features handcrafted.

IMPORTANT — résolution : le modèle a appris sur des pixels NATIFS. Testé en
conditions réelles, l'inférence sur l'image GUI downscalée (max_dim 8192)
diverge fortement (~23 % d'accord avec la voie native). Ce module charge donc
le CZI pleine résolution lui-même (voie par défaut, ~3 Go RAM une fois
chargée) et n'utilise le composite downscalé qu'en repli.

Sortie : une classe par noyau parmi celles du checkpoint (Vert/Rouge/Bleu,
+ Jaune si présent), re-mappée sur le format multi-label de la GUI
(is_green, is_red, is_blue). Sous le seuil de confiance (0.35 par défaut :
le softmax du modèle est peu confiant ; ce seuil classe ~99 % des noyaux
tout en gardant la qualité de l'argmax) -> non-classé.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

import torch
import torch.nn as nn

try:
    import timm
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Le classifieur CNN nécessite 'torch' et 'timm' : pip install torch timm"
    ) from e


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PATCH_SIZE = 128   # taille native des crops d'entraînement

# Mapping classe prédite -> (is_green, is_red, is_blue).
# Jaune = recouvrement vert+rouge (AQP2 + AE1).
CLASS_TO_FLAGS: dict[str, Tuple[int, int, int]] = {
    "Vert":  (1, 0, 0),
    "Rouge": (0, 1, 0),
    "Bleu":  (0, 0, 1),
    "Jaune": (1, 1, 0),
}


def handcrafted_features(rgb01: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Les 3 features géométriques du training (copie exacte de
    patch_classifier_train.handcrafted_features) :

      f0 : ratio intra-noyau / anneau — canal VERT ;
      f1 : idem canal ROUGE ;
      f2 : non-uniformité angulaire du BLEU (12 secteurs, CV) — invariante
           en rotation.

    rgb01 en ordre RGB (rouge=ch0, vert=ch1, bleu=ch2).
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

    g, rch, bch = rgb01[..., 1], rgb01[..., 0], rgb01[..., 2]
    f_green = (g[mask > 0.5].mean() + eps) / (g[ring].mean() + eps) if ring.any() else 1.0
    f_red = (rch[mask > 0.5].mean() + eps) / (rch[ring].mean() + eps) if ring.any() else 1.0

    if ring.any():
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


class PatchNet(nn.Module):
    """Réplique exacte de l'architecture d'entraînement (prtrained=False ici :
    tous les poids viennent du checkpoint)."""

    def __init__(self, backbone: str = "resnet18", n_classes: int = 3,
                 use_mask: bool = True, dropout: float = 0.2):
        super().__init__()
        self.feat = timm.create_model(
            backbone, pretrained=False, num_classes=0,
            in_chans=4 if use_mask else 3,
        )
        fd = self.feat.num_features
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(fd + 3, n_classes))

    def forward(self, img: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.feat(img), hand], dim=1))


class TorchPatchClassifier:
    """Charge best_model.pt et classe les noyaux d'une lame.

    Deux sources d'image possibles :

    - NATIVE (recommandée) : si `czi_path` est fourni, les patches sont
      croppés directement dans le CZI pleine résolution avec la recette
      EXACTE de l'entraînement (fenêtre 128 px natifs, normalisation
      percentile [0.5, 99.5] par canal, poids composite 0.6/0.6/0.6+0.4).
      Testé : à résolution GUI downscalée le modèle diverge (23 % d'accord)
      car il a appris sur des pixels natifs — cette voie est donc la seule
      fidèle. Coût : ~3 Go RAM pour le CZI (chargé une fois, conservé).
    - COMPOSITE (repli) : crops dans l'image build_composite fournie ;
      la fenêtre est corrigée par native_scale pour retrouver le champ de
      vision natif, mais la perte de détail du downscale dégrade l'accord.

    Dans les deux cas les coordonnées des noyaux sont exprimées dans
    l'image fournie (GUI), et multipliées par native_scale côté natif.
    """

    def __init__(self, model_path: str, device: Optional[str] = None,
                 batch_size: int = 64, conf_threshold: float = 0.35,
                 czi_path: Optional[str] = None,
                 channels: Tuple[int, int, int, int] = (0, 1, 2, 3)):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        self.model_path = str(model_path)
        self.backbone = cfg.get("backbone", "resnet18")
        self.img_size = int(cfg.get("img_size", 224))
        self.use_mask = bool(cfg.get("use_mask", True))
        self.class_names: List[str] = list(cfg.get("classes", ["Bleu", "Rouge", "Vert"]))
        self.median_r = float(cfg.get("median_r", 12.5))   # px NATIFS
        self.batch_size = int(batch_size)
        self.conf_threshold = float(conf_threshold)
        self.czi_path = czi_path
        self.channels = tuple(channels)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = PatchNet(self.backbone, len(self.class_names),
                              self.use_mask)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()

        unknown = [c for c in self.class_names if c not in CLASS_TO_FLAGS]
        if unknown:
            print(f"[CNN] ATTENTION classes sans mapping G/R/B : {unknown} "
                  "-> traitées comme non-classées")

        self._native: Optional[np.ndarray] = None
        self._bounds: List[Tuple[float, float]] = []

    # ── Données natives (recette d'entraînement) ─────────────────────────

    def _ensure_native(self) -> bool:
        """Charge le CZI natif et matérialise les 4 canaux normalisés u8.

        Bornes percentiles [0.5, 99.5] calculées sur un sous-échantillon
        1 pixel / 16 (comme à l'export de la base d'entraînement), puis
        appliquées UNE FOIS à toute l'image : les patches deviennent de
        simples tranches u8 (rapide, ~1.5 Go RAM au lieu de ~3 Go en
        uint16).
        """
        if self._native is not None:
            return True
        if not self.czi_path:
            return False
        from czifile import imread
        print("[CNN] Chargement du CZI pleine resolution pour les patches "
              "(une seule fois) ...")
        arr = np.squeeze(imread(self.czi_path))
        if arr.ndim < 3:
            print("[CNN] CZI sans dimension canal : voie composite uniquement.")
            return False
        n_ch, Hn, Wn = arr.shape[0], arr.shape[1], arr.shape[2]
        chs_u8 = np.empty((n_ch, Hn, Wn), dtype=np.uint8)
        chunk = max(1, (1 << 28) // max(Wn, 1))   # ~256 Mo de float32 par passe
        for c in range(n_ch):
            print(f"[CNN] Normalisation canal {c+1}/{n_ch}...")
            sub = arr[c].ravel()[::16].astype(np.float32)
            lo, hi = np.percentile(sub, [0.5, 99.5])
            hi = max(float(hi), float(lo) + 1e-6)
            for y0 in range(0, Hn, chunk):
                y1 = min(Hn, y0 + chunk)
                # Division exacte (pas de réciproque) : réplique au bit près
                # la recette d'export (np.clip((a - lo) / (hi - lo)) * 255).
                blk = (arr[c][y0:y1].astype(np.float32) - lo) / (hi - lo)
                np.clip(blk, 0.0, 1.0, out=blk)
                blk *= 255.0
                chs_u8[c, y0:y1] = blk.astype(np.uint8)
            del blk
        del arr
        self._native = chs_u8
        self._bounds = []   # plus utiles : normalisation déjà appliquée
        print(f"[CNN] Canaux natifs normalisés prêts "
              f"({n_ch} x {Wn}x{Hn}, {chs_u8.nbytes / 1e9:.1f} Go RAM).")
        return True

    def _patch_bgr_native(self, cx: int, cy: int) -> np.ndarray:
        """Patch composite BGR 128x128 px NATIFS centré (cx, cy).

        Réplique exacte de _patch() dans arrow_gt_extractor.export_db :
        padding noir hors image, canaux déjà normalisés percentile par
        _ensure_native, composite 0.6 vert/rouge/bleu + 0.4 blanc.
        """
        data = self._native
        assert data is not None
        Hn, Wn = data.shape[1], data.shape[2]
        half = PATCH_SIZE // 2
        x0, x1 = cx - half, cx - half + PATCH_SIZE
        y0, y1 = cy - half, cy - half + PATCH_SIZE
        gx0, gy0 = max(0, x0), max(0, y0)
        gx1, gy1 = min(Wn, x1), min(Hn, y1)

        def ch(c: int) -> np.ndarray:
            a = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
            if gx1 > gx0 and gy1 > gy0:
                a[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = data[c][gy0:gy1, gx0:gx1]
            return a

        w_u8 = ch(self.channels[0])
        # Recette identique à arrow_gt_extractor._patch() : canaux chroma
        # à pleine intensité (PAS de ×0.6) + blanc DAPI ×0.4 — la recette
        # build_composite (×0.6) est celle du viewer, pas celle utilisée
        # pour exporter les patches d'entraînement.
        comp = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.int16)
        comp[:, :, 0] = ch(self.channels[3]).astype(np.int16)               # bleu
        comp[:, :, 1] = ch(self.channels[1]).astype(np.int16)               # vert
        comp[:, :, 2] = ch(self.channels[2]).astype(np.int16)               # rouge
        comp += ((w_u8.astype(np.int16) * 4) // 10)[:, :, None]            # blanc * 0.4
        return np.clip(comp, 0, 255).astype(np.uint8)

    # ── Construction des entrées (identique au training) ─────────────────

    def _tensor_from_patch_bgr(self, patch_bgr: np.ndarray,
                               r_native: float) -> Tuple[np.ndarray, np.ndarray]:
        """Patch BGR (128 px natifs de champ de vision) -> (image 4 canaux
        normalisée à img_size, features handcrafted).

        r_native : rayon du noyau en px NATIFS (le masque est mis à
        l'échelle img_size/PATCH_SIZE comme au training).
        """
        s = patch_bgr.shape[0]
        S = self.img_size
        rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
        if S != s:
            rgb = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_LINEAR)
        rgb01 = rgb.astype(np.float32) / 255.0

        mask = np.zeros((S, S), dtype=np.float32)
        if self.use_mask:
            cv2.circle(mask, (S // 2, S // 2),
                       max(2, int(round(r_native * (S / PATCH_SIZE)))),
                       1.0, -1)

        feats = handcrafted_features(rgb01, mask)
        rgb_n = (rgb01 - np.array(IMAGENET_MEAN, dtype=np.float32)) \
            / np.array(IMAGENET_STD, dtype=np.float32)
        chans = [np.ascontiguousarray(rgb_n.transpose(2, 0, 1))]
        if self.use_mask:
            chans.append(((mask * 2.0 - 1.0))[None, :, :])
        img = np.concatenate(chans, axis=0)
        return img, feats

    def _build_input(self, composite: np.ndarray, cx: int, cy: int,
                     r_est: float, native_scale: float = 1.0,
                     win_side: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Entrées depuis l'image composite fournie (voie de repli).

        composite : image BGR uint8 (build_composite), résolution GUI.
        Les patches d'entraînement couvraient 128 px NATIFS : sur une image
        downscalée d'un facteur native_scale, la même zone ne fait plus que
        128/native_scale px -> on croppe cette fenêtre ; le rayon du masque
        devient r_est * native_scale (px natifs). À résolution native
        (native_scale=1) ceci redonne exactement le prétraitement du
        training (moins la fidélité pixel du CZI).
        """
        s = PATCH_SIZE if win_side is None else int(win_side)
        half = s // 2
        H, W = composite.shape[:2]

        x0, x1 = cx - half, cx - half + s
        y0, y1 = cy - half, cy - half + s
        gx0, gy0 = max(0, x0), max(0, y0)
        gx1, gy1 = min(W, x1), min(H, y1)
        patch_bgr = np.zeros((s, s, 3), dtype=np.uint8)
        if gx1 > gx0 and gy1 > gy0:
            patch_bgr[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = \
                composite[gy0:gy1, gx0:gx1]

        rr = r_est if r_est and r_est > 0 else self.median_r / max(native_scale, 1e-6)
        return self._tensor_from_patch_bgr(patch_bgr, rr * native_scale)

    def _build_input_auto(self, composite: Optional[np.ndarray], cx: int,
                          cy: int, r_est: float,
                          native_scale: float) -> Tuple[np.ndarray, np.ndarray]:
        """Voie native si le CZI est chargé, sinon composite."""
        if self._native is not None:
            sc = max(native_scale, 1e-6)
            cxn, cyn = int(round(cx * sc)), int(round(cy * sc))
            rr = r_est * sc if r_est and r_est > 0 else self.median_r
            return self._tensor_from_patch_bgr(self._patch_bgr_native(cxn, cyn), rr)
        assert composite is not None
        win_side = None
        if native_scale > 1.01:
            win_side = max(16, int(round(PATCH_SIZE / native_scale)))
        return self._build_input(composite, int(cx), int(cy), float(r_est),
                                 native_scale, win_side)

    # ── Inférence ─────────────────────────────────────────────────────────

    @torch.inference_mode()
    def predict_probs_patches(self, composite: Optional[np.ndarray],
                              centers_and_r: Sequence[Tuple[int, int, float]],
                              native_scale: float = 1.0,
                              show_progress: bool = True) -> np.ndarray:
        """Probabilités (n, n_classes) pour une liste (cx, cy, r_est).

        Coordonnées dans l'image GUI ; `composite` peut être None si la
        voie native est disponible.
        """
        n = len(centers_and_r)
        probs = np.zeros((n, len(self.class_names)), dtype=np.float32)
        use_amp = self.device.type == "cuda"

        it = range(0, n, self.batch_size)
        if show_progress:
            it = tqdm(it, desc="Classification CNN",
                      total=(n + self.batch_size - 1) // self.batch_size,
                      mininterval=0.5)
        for start in it:
            chunk = centers_and_r[start:start + self.batch_size]
            imgs, hands = [], []
            for cx, cy, r_est in chunk:
                im, fe = self._build_input_auto(composite, int(cx), int(cy),
                                                float(r_est), native_scale)
                imgs.append(im)
                hands.append(fe)
            batch = torch.from_numpy(np.stack(imgs)).to(self.device)
            hand_t = torch.from_numpy(np.stack(hands)).to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=use_amp):
                logits = self.model(batch, hand_t)
            probs[start:start + len(chunk)] = torch.softmax(logits.float(),
                                                            dim=1).cpu().numpy()
        return probs

    def classify_composite(
        self,
        composite: Optional[np.ndarray],
        nuclei: Sequence[Tuple[int, int, int, float]],
        native_scale: float = 1.0,
        show_progress: bool = True,
    ) -> List[Tuple[int, int, bool, bool, bool, float]]:
        """Classe tous les noyaux -> liste ClassificationResult.

        nuclei : liste (cx, cy, area, r_est) en pixels de `composite`
            (résolution GUI) ; les coordonnées sont re-projetées en natif
            si le CZI est chargé.
        composite : image build_composite de la GUI ; peut être None si la
            voie native est disponible.
        native_scale : ratio résolution native / résolution GUI (cf.
            load_and_detect) ; >1 si l'image a été downscalée.
        Retourne (cx, cy, is_green, is_red, is_blue, r_est), coordonnées
        GUI conservées.

        Une seule classe par noyau ; sous conf_threshold -> non-classé.
        """
        if self.czi_path and not self._ensure_native():
            print("[CNN] CZI natif indisponible : repli sur patches composite "
                  "(fidelite moindre).")
        centers = [(cx, cy, r_est) for cx, cy, _a, r_est in nuclei]
        probs = self.predict_probs_patches(composite, centers,
                                           native_scale=native_scale,
                                           show_progress=show_progress)
        # Probabilités alignées sur `nuclei`/le résultat retourné :
        # exploitables par le visualiseur de patches de la GUI (dashboard
        # diagnostic, cf. AUDIT_SOTA_2026.md Phase 2).
        self.last_probas_ = np.asarray(probs)
        self.last_probas_centers_ = [(int(cx), int(cy))
                                     for cx, cy, _a, _r in nuclei]

        results: List[Tuple[int, int, bool, bool, bool, float]] = []
        for i, (cx, cy, _area, r_est) in enumerate(nuclei):
            p = probs[i]
            k = int(np.argmax(p))
            g, r, b = False, False, False
            if p[k] >= self.conf_threshold:
                flags = CLASS_TO_FLAGS.get(self.class_names[k])
                if flags is not None:
                    g, r, b = bool(flags[0]), bool(flags[1]), bool(flags[2])
            results.append((int(cx), int(cy), g, r, b, r_est))
        return results

    # ── Classification directe de patches fichiers (tests/diagnostic) ────

    @torch.inference_mode()
    def predict_files(self, paths: Sequence[str]) -> List[Tuple[str, float]]:
        """Classe des PNG 128x128 déjà exportés (db/). Retourne [(classe, conf)]."""
        out: List[Tuple[str, float]] = []
        use_amp = self.device.type == "cuda"
        for start in range(0, len(paths), self.batch_size):
            chunk = paths[start:start + self.batch_size]
            imgs, hands = [], []
            for p in chunk:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise IOError(f"Lecture impossible : {p}")
                im, fe = self._tensor_from_patch_bgr(bgr, self.median_r)
                imgs.append(im)
                hands.append(fe)
            batch = torch.from_numpy(np.stack(imgs)).to(self.device)
            hand_t = torch.from_numpy(np.stack(hands)).to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=use_amp):
                logits = self.model(batch, hand_t)
            pr = torch.softmax(logits.float(), dim=1).cpu().numpy()
            for row in pr:
                k = int(np.argmax(row))
                out.append((self.class_names[k], float(row[k])))
        return out


def default_model_path() -> Optional[str]:
    """Chemin du checkpoint entraîné s'il existe sur cette machine."""
    cand = Path.home() / "Documents" / "MAIA" / "Rein_de_rat" / \
        "transfer_13310902_files_08a049aa" / \
        "2021_05_18__0969gtAQP2nov_rbAE1_gt_out" / "clf_out" / "best_model.pt"
    return str(cand) if cand.exists() else None
