"""
autolabel_iterative.py
──────────────────────
Boucle d'auto-labelisation « ReSAM-like » (audit SOTA 2026, reco R3) :

  itération 1  : détection sur l'image (preset courant) + association aux
                 flèches GT (arrow_gt_extractor) → pseudo-masques disques
  itération 2+ : optionnel — ré-entraînement/finetune Cellpose sur les
                 pseudo-masques (--train), puis re-détection avec le
                 modèle affiné → pseudo-masques améliorés.

Ce que la boucle produit (par itération, dans --out/iter_N/) :
  - white_u8.png          : canal blanc (entrée d'entraînement Cellpose)
  - pseudo_mask.png       : masque d'instances int32 (1..K), disques de
                            rayon r_est à l'échelle de détection
  - pseudo_mask_<classe>.png : masque binaire par classe (vert/rouge/…)
  - manifest.json         : stats (appariés / non appariés / par classe),
                            paramètres et chemins, pour traçabilité.

Les pseudo-masques sont ensuite :
  - utilisables pour un finetune Cellpose v4 (`--train`, tentative
    automatique avec l'API du moment, sinon instructions affichées) ;
  - ou importés manuellement (GUI « human-in-the-loop ») pour correction
    avant ré-entraînement — workflow recommandé (2-3 itérations).

Usage typique :
  python autolabel_iterative.py \
      --czi "C:/.../2021_05_18__0969gtAQP2nov_rbAE1Original.czi" \
      --xlsx "C:/.../arrows.xlsx" \
      --preset presets/cellpose_optimized.json \
      --out autolabel_out
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.cell_classifier_core import (  # noqa: E402
    Config, load_and_detect,
)
from arrow_gt_extractor import (  # noqa: E402
    Arrow, associate_arrows_to_nuclei, parse_arrows, parse_legend,
)

CLASS_NAMES = ["Vert", "Rouge", "Bleu", "Jaune", "Negatif"]


def load_gt_arrows(xlsx_path: str) -> List[Arrow]:
    """Charge les flèches GT depuis le XLSX ZEN (même code que
    optimize_thresholds.load_gt_arrows, sans dépendre d'optuna)."""
    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    legend = parse_legend(wb)
    arrows = parse_arrows(Path(xlsx_path), legend)
    wb.close()
    counts: Dict[str, int] = {}
    for a in arrows:
        counts[a.label] = counts.get(a.label, 0) + 1
    print(f"  {len(arrows)} flèches GT : {counts}")
    return arrows


def load_preset(path: str) -> Config:
    """Construit un Config depuis un preset JSON (champs inconnus ignorés)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    valid = {f.name for f in dataclasses.fields(Config)}
    cfg = Config(**{k: v for k, v in data.items() if k in valid})
    cfg.czi_path = data.get("czi_path", cfg.czi_path)
    return cfg


def build_pseudo_masks(
    data: dict,
    arrows: List[Arrow],
    matches: Dict[int, "object"],
    r_mult: float,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], dict]:
    """Rend les pseudo-masques disques à l'échelle de détection.

    Pour chaque flèche APPARIÉE : disque plein de rayon
    max(3, r_est_natif × r_mult / scale_det) au centroïde du noyau
    apparié. Les disques de classes différentes ne s'écrasent pas (le
    premier dessiné gagne — ordre Vert→Rouge→Bleu→Jaune pour que les
    signaux priment sur Jaune).

    Retourne (label_map int32, {classe: masque binaire uint8}, stats).
    """
    # Audit P2-1 (18/11/2026) : validation de r_mult
    if r_mult <= 0:
        raise ValueError(f"r_mult doit être > 0, reçu {r_mult}. "
                         "Vérifiez le paramètre --r-mult.")
    scale = float(data.get("native_scale", 1.0))
    H, W = data["white_u8"].shape
    label_map = np.zeros((H, W), dtype=np.int32)

    cls_order = ["Vert", "Rouge", "Bleu", "Jaune"]
    bin_masks = {c: np.zeros((H, W), dtype=np.uint8) for c in cls_order}
    n_matched = n_unmatched = 0
    per_class: Dict[str, int] = {c: 0 for c in cls_order}
    unmatched: List[int] = []

    for a in arrows:
        m = matches.get(a.arrow_id)
        if m is None:
            n_unmatched += 1
            unmatched.append(a.arrow_id)
            continue
        n_matched += 1
        lab = cls_order.index(a.label) + 1 if a.label in cls_order else 0
        if lab == 0:
            continue
        r = max(3.0, m.r_est * r_mult / scale)
        cx, cy = m.cx / scale, m.cy / scale
        y0, y1 = max(0, int(cy - r)), min(H, int(cy + r) + 1)
        x0, x1 = max(0, int(cx - r)), min(W, int(cx + r) + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        sub = label_map[y0:y1, x0:x1]
        sub[disk] = lab                       # les signaux écrasent Jaune
        bin_masks[a.label][y0:y1, x0:x1][disk] = 255
        per_class[a.label] += 1

    stats = {
        "n_arrows": len(arrows),
        "n_matched": n_matched,
        "n_unmatched": n_unmatched,
        "unmatched_arrow_ids": unmatched,
        "matched_per_class": per_class,
        "r_mult": r_mult,
        "native_scale": scale,
        "det_shape": [int(W), int(H)],
    }
    return label_map, bin_masks, stats


def save_png(arr: np.ndarray, path: Path) -> None:
    """Écrit un PNG (PIL) — uint8 2D ou RGB/RGBA."""
    from PIL import Image
    if arr.ndim == 2 and arr.max(initial=0) > 255:
        # masque int32 → version visualisable (labels × 20, clip 255)
        vis = np.clip(arr.astype(np.float32) * 20.0, 0, 255).astype(np.uint8)
        Image.fromarray(vis).save(path)
    else:
        Image.fromarray(arr).save(path)


def try_cellpose_finetune(out_dir: Path, r_mult: float) -> Optional[str]:
    """Tentative de finetune Cellpose v4 sur les pseudo-masques (R3).

    L'API d'entraînement de Cellpose 4.x (cpsam) diffère des versions 2/3
    et évolue encore : on essaie les points d'entrée documentés
    (models.CellposeModel + train.train_seg) dans un try/except ; en cas
    d'échec, on affiche la recette manuelle au lieu de planter.
    """
    img_path = out_dir / "white_u8.png"
    mask_path = out_dir / "pseudo_mask.png"
    try:
        import torch
        from cellpose import models, train  # API 4.x
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  [finetune] Cellpose v4 API détectée, GPU={dev}")
        model = models.CellposeModel(gpu=(dev == "cuda"))
        out = train.train_seg(
            model.net,
            train_data=[str(img_path)],
            train_labels=[str(mask_path)],
            save_path=str(out_dir),
            channels=None,          # v4/cpsam : pas de canaux
            rescale=True,
            n_epochs=50,
            learning_rate=1e-5,
            weight_decay=1e-5,
        )
        print(f"  [finetune] Terminé -> {out}")
        return str(out)
    except Exception as e:
        print("  [finetune] Finetune automatique indisponible ("
              f"{type(e).__name__}: {e}).")
        print("  [finetune] Recette manuelle (recommandée) :")
        print(f"    1. corriger {mask_path.name} (GUI human-in-the-loop)")
        print(f"    2. python -c \"from cellpose import models, train; "
              f"m=models.CellposeModel(gpu=True); "
              f"train.train_seg(m.net, "
              f"train_data=[r'{img_path}'], "
              f"train_labels=[r'{mask_path}'], "
              f"save_path=r'{out_dir}', n_epochs=100)\"")
        print("    3. pointer cellpose_model/preset sur le modèle affiné "
              "puis relancer une itération (--iter 2)")
        return None


def run_iteration(cfg: Config, arrows: List[Arrow], out_root: Path,
                  iter_idx: int, r_mult: float,
                  cached: Optional[dict] = None) -> Tuple[dict, Optional[str]]:
    """Une itération : détection → association → pseudo-masques → PNG."""
    iter_dir = out_root / f"iter_{iter_idx}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Itération {iter_idx} -> {iter_dir} ===")

    t0 = time.time()
    data = load_and_detect(cfg, cached=cached)
    print(f"  Détection : {len(data['nuclei'])} noyaux "
          f"({time.time() - t0:.1f}s)")

    matches = associate_arrows_to_nuclei(
        arrows, data["nuclei"],
        # Audit P0-1 (18/11/2026) : load_and_detect n'expose PAS
        # "scale_det" mais "native_scale" (px natifs par px détection,
        # même convention) — l'ancienne clé levait un KeyError systématique.
        float(data.get("native_scale", 1.0)), tol_px=40.0)
    label_map, bin_masks, stats = build_pseudo_masks(
        data, arrows, matches, r_mult)
    stats["detection_method"] = cfg.detection_method
    stats["cellpose_diameter"] = cfg.cellpose_diameter
    stats["n_nuclei"] = len(data["nuclei"])

    save_png(data["white_u8"], iter_dir / "white_u8.png")
    save_png(label_map, iter_dir / "pseudo_mask.png")
    for c, m in bin_masks.items():
        save_png(m, iter_dir / f"pseudo_mask_{c.lower()}.png")

    manifest = {"iteration": iter_idx, "stats": stats,
                "czi": cfg.czi_path, "preset": str(out_root / "preset_used.json")}
    with open(iter_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  Appariées : {stats['n_matched']}/{stats['n_arrows']} "
          f"({stats['matched_per_class']}) — non appariées : "
          f"{stats['n_unmatched']}")
    print(f"  -> {iter_dir / 'pseudo_mask.png'} (+ masques par classe)")
    return data, stats


def main() -> int:
    p = argparse.ArgumentParser(
        description="Boucle d'auto-labelisation (audit R3) : détection + "
                    "flèches GT -> pseudo-masques pour finetune Cellpose.")
    p.add_argument("--czi", required=True, help="Image CZI source")
    p.add_argument("--xlsx", required=True, help="XLSX des flèches GT ZEN")
    p.add_argument("--preset", required=True, help="Preset JSON (Config)")
    p.add_argument("--out", default="autolabel_out",
                   help="Dossier de sortie (défaut: autolabel_out)")
    p.add_argument("--iters", type=int, default=1,
                   help="Nombre d'itérations (1 = pseudo-masques seuls, "
                        "2-3 = boucle avec finetune entre chaque)")
    p.add_argument("--r-mult", type=float, default=1.0,
                   help="Multiplicateur du rayon des disques pseudo-"
                        "masques (défaut 1.0 = rayon r_est mesuré)")
    p.add_argument("--train", action="store_true",
                   help="Tenter le finetune Cellpose v4 sur les "
                        "pseudo-masques entre les itérations")
    p.add_argument("--gpu", action="store_true", default=True,
                   help="Force l'usage GPU Cellpose (défaut: activé)")
    args = p.parse_args()

    cfg = load_preset(args.preset)
    cfg.czi_path = args.czi
    if args.gpu:
        cfg.cellpose_gpu = True

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    # Preset utilisé, figé pour reproductibilité
    with open(out_root / "preset_used.json", "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2, ensure_ascii=False)

    arrows = load_gt_arrows(args.xlsx)

    cached = None
    finetuned = None
    for i in range(1, max(1, args.iters) + 1):
        if finetuned:
            # itération suivante : partir du modèle affiné est du ressort
            # du preset ; ici on réutilise le cache de détection (même
            # modèle) et on re-filtre : la valeur ajoutée vient surtout
            # des corrections humaines inter-itérations.
            print("  (itérations suivantes réutilisent le cache détection ; "
                  "pointer le preset sur le modèle affiné pour une vraie "
                  "re-détection)")
        cached, _ = run_iteration(cfg, arrows, out_root, i, args.r_mult,
                                  cached=cached)
        if args.train and i < args.iters:
            finetuned = try_cellpose_finetune(out_root / f"iter_{i}",
                                              args.r_mult)

    print("\nTerminé. Workflow recommandé : corriger les pseudo-masques "
          "(iter_1), finetuner (--train), relancer avec le modèle affiné, "
          "2-3 fois (cf. AUDIT_SOTA_2026.md §R3).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
