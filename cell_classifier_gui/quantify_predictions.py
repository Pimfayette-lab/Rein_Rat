"""Quantification des prédictions CNN sur une lame entière (calibration).

Outil d'aide à la décision pour :
  1. calibrer le seuil de rejet (--reject-threshold) : distribution des
     max(softmax) sur TOUS les noyaux détectés de la lame ;
  2. valider l'ajout de la classe Negatif : proportion prédite par classe,
     sans puis avec seuil de rejet, comparée aux proportions GT des flèches
     xlsx quand elles sont disponibles (comparaison INDICATIVE : les flèches
     ne couvrent qu'une fraction des noyaux de la lame).

Usage :
    python quantify_predictions.py <image.czi> [--model best_model.pt]
        [--xlsx annotations.xlsx | --xlsx dossier/] [--reject 0.0 0.35 0.5 0.6]
        [--detection-method watershed|cellpose] [--det-max-dim 8192]
        [--out rapport.json]

Sorties (console + JSON + histogramme PNG) :
    - répartition argmax brute par classe du checkpoint (+ non-mappé) ;
    - pour chaque seuil de rejet : % noyaux conservés, répartition par
      classe et par canal GUI (G/R/B/non-classé) ;
    - statistiques de la confiance max(softmax) (médiane, déciles) ;
    - si --xlsx : proportions GT des flèches vs prédictions avec rejet.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.cell_classifier_core import (  # noqa: E402
    Config, load_and_detect,
)
from core.torch_patch_classifier import (  # noqa: E402
    TorchPatchClassifier, CLASS_TO_FLAGS,
)


def _gt_from_csv(csv_path: Path):
    """Lit un *_arrows.csv et retourne (proportions, n) ou None."""
    import csv as _csv
    counts: Counter = Counter()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            lbl = (row.get("label") or "").strip()
            if lbl:
                counts[lbl] += 1
    total = sum(counts.values())
    if not total:
        return None
    return ({k: v / total for k, v in sorted(counts.items())}, total)


def _resolve_gt(xlsx_path: Path, czi_stem: str):
    """Résout le fichier GT arrows depuis un .xlsx, un .csv, ou un dossier.

    - .csv  : lecture directe
    - .xlsx : cherche *_gt_out/*_arrows.csv associé
    - dossier : cherche *_gt_out/*_arrows.csv dedanus, priorise celui
      dont le nom contient czi_stem
    """
    if xlsx_path.is_dir():
        cands = sorted(xlsx_path.glob("*_gt_out/*_arrows.csv"))
        if not cands:
            cands = sorted(xlsx_path.glob("*_arrows.csv"))
        if not cands:
            raise FileNotFoundError(
                f"Aucun *_arrows.csv trouvé dans {xlsx_path}")
        best = None
        for c in cands:
            if czi_stem.lower() in c.stem.lower():
                best = c
                break
        if best is None:
            best = cands[0]
        return _gt_from_csv(best)
    if xlsx_path.suffix.lower() == ".csv":
        return _gt_from_csv(xlsx_path)
    # .xlsx : chercher le CSV associé
    stem = xlsx_path.stem
    cand = xlsx_path.parent / f"{stem}_gt_out" / f"{stem}_arrows.csv"
    if not cand.exists():
        raise FileNotFoundError(cand)
    return _gt_from_csv(cand)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("czi_path")
    p.add_argument("--model", required=True, help="Checkpoint .pt du CNN")
    p.add_argument("--xlsx", default=None,
                   help="XLSX, CSV, ou dossier contenant *_gt_out/*_arrows.csv "
                        "pour comparer aux proportions GT des flèches")
    p.add_argument("--reject", type=float, nargs="*",
                   default=[0.0, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6],
                   help="Seuils de rejet à évaluer")
    p.add_argument("--detection-method", choices=["watershed", "cellpose"],
                   default="watershed")
    p.add_argument("--min-circularity", type=float, default=0.0,
                   help="Filtrage circularite (0=desactive)")
    p.add_argument("--det-max-dim", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", default=None, help="JSON de sortie")
    args = p.parse_args(argv)

    czi = Path(args.czi_path).resolve()
    if not czi.exists():
        print(f"Introuvable : {czi}")
        return 2
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        print(f"Modèle introuvable : {model_path}")
        return 2

    cfg = Config(czi_path=str(czi))
    cfg.detection_method = args.detection_method
    cfg.min_circularity = args.min_circularity
    cfg.max_dim = args.det_max_dim
    data = load_and_detect(cfg)
    nuclei = data["nuclei"]
    native_scale = float(data.get("native_scale", 1.0))
    n_total = len(nuclei)

    if n_total == 0:
        print("Aucun noyau détecté sur cette lame.")
        return 1

    clf = TorchPatchClassifier(
        str(model_path),
        czi_path=str(czi),
        channels=(cfg.ch_white, cfg.ch_green, cfg.ch_red, cfg.ch_blue),
        batch_size=args.batch_size,
        conf_threshold=0.0,   # on veut les probas BRUTES ici
    )
    probs = clf.predict_probs_patches(
        data["composite"], [(x, y, r) for x, y, _a, r in nuclei],
        native_scale=native_scale, show_progress=True)

    conf = probs.max(axis=1)
    amax = probs.argmax(axis=1)
    names = clf.class_names

    def flags_of(k: int):
        return CLASS_TO_FLAGS.get(names[int(k)], (0, 0, 0))

    # ── Répartition argmax brute ──
    raw_counts = Counter(names[k] for k in amax)
    unmapped = raw_counts.pop("<inconnu>", 0)
    lines = []
    lines.append(f"Lame           : {czi.name}")
    lines.append(f"Modèle         : {model_path}")
    lines.append(f"Détection      : {args.detection_method} "
                 f"(max_dim={args.det_max_dim}), échelle natif/GUI={native_scale:.2f}")
    lines.append(f"Noyaux totaux  : {n_total}")
    lines.append("")
    lines.append("── Répartition ARGMAX brute (sans rejet) ──")
    for cname in names:
        lines.append(f"  {cname:<8}: {raw_counts.get(cname, 0):7d} "
                     f"({100.0 * raw_counts.get(cname, 0) / n_total:5.1f}%)")
    if unmapped:
        lines.append(f"  <inconnu>: {unmapped}")

    # ── Confiance max(softmax) ──
    qs = np.percentile(conf, [10, 25, 50, 75, 90])
    lines.append("")
    lines.append("── Confiance max(softmax), tous noyaux ──")
    lines.append(f"  déciles 10/25/50/75/90 : "
                 + " ".join(f"{q:.3f}" for q in qs))

    # Histogramme PNG
    hist_path = None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(np.clip(conf, 0, 1), bins=50, range=(0, 1), color="#4682b4")
        for thr in args.reject:
            if thr > 0:
                ax.axvline(thr, color="crimson", ls="--", lw=1)
                ax.text(thr, ax.get_ylim()[1] * 0.95, f"{thr:.2f}",
                        color="crimson", fontsize=8, ha="right")
        ax.set_xlabel("max(softmax)")
        ax.set_ylabel("noyaux")
        ax.set_title(f"Distribution de confiance — {czi.stem}")
        hist_path = czi.parent / "confiance_histogramme.png"
        fig.tight_layout()
        fig.savefig(hist_path, dpi=130)
        plt.close(fig)
        lines.append(f"  histogramme -> {hist_path}")
    except Exception as e:
        lines.append(f"  (histogramme indisponible : {e})")

    # ── Effet des seuils de rejet ──
    g_flags = np.array([flags_of(k)[0] for k in amax], dtype=bool)
    r_flags = np.array([flags_of(k)[1] for k in amax], dtype=bool)
    b_flags = np.array([flags_of(k)[2] for k in amax], dtype=bool)
    lines.append("")
    lines.append("── Effet du seuil de rejet (garde-fou) ──")
    lines.append(f"  {'seuil':>6} {'classés':>8} {'G':>7} {'R':>7} {'B':>7} "
                 f"{'non-classés':>12}")
    threshold_table = []
    for thr in args.reject:
        keep = conf >= thr
        nk = int(keep.sum())
        row = {
            "threshold": thr,
            "kept": nk,
            "kept_pct": round(100.0 * nk / n_total, 1),
            "green": int((g_flags & keep).sum()),
            "red": int((r_flags & keep).sum()),
            "blue": int((b_flags & keep).sum()),
            "unclassified": n_total - nk,
        }
        threshold_table.append(row)
        lines.append(f"  {thr:>6.2f} {row['kept_pct']:>7.1f}% "
                     f"{row['green']:>7d} {row['red']:>7d} {row['blue']:>7d} "
                     f"{row['unclassified']:>12d}")

    # ── Comparaison aux GT (indicative) ──
    gt_info = {}
    if args.xlsx:
        xp = Path(args.xlsx)
        out_gt = None
        try:
            out_gt = _resolve_gt(xp, czi.stem)
        except Exception as e:
            lines.append(f"  (GT illisible : {e})")
        if out_gt:
            props, n_gt = out_gt
            thr_ref = 0.35
            keep = conf >= thr_ref
            nk = max(int(keep.sum()), 1)
            lines.append("")
            lines.append(f"── Proportions GT flèches (n={n_gt}) vs prédictions "
                         f"(rejet {thr_ref:.2f}) — INDICATIF ──")
            for cname, gp in props.items():
                pp = raw_counts.get(cname, 0) / nk
                lines.append(f"  {cname:<8} GT {100 * gp:5.1f}%   "
                             f"prédit {100 * pp:5.1f}%   écart {100 * (pp - gp):+5.1f} pts")
            gt_info = {"proportions": props, "n": n_gt}

    report = "\n".join(lines)
    print("\n" + report)

    out_json = Path(args.out) if args.out else \
        czi.parent / f"quantification_{czi.stem}.json"
    out_json.write_text(json.dumps({
        "czi": str(czi), "model": str(model_path),
        "detection": args.detection_method, "nuclei": n_total,
        "native_scale": native_scale,
        "argmax_raw": dict(raw_counts),
        "confidence_percentiles": {"p10": float(qs[0]), "p25": float(qs[1]),
                                   "median": float(qs[2]), "p75": float(qs[3]),
                                   "p90": float(qs[4])},
        "thresholds": threshold_table,
        "gt": gt_info,
        "report": report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nJSON -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
