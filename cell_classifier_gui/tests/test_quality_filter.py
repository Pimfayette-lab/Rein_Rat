"""Tests du filtre qualité post-détection (sans Cellpose ni CZI).

Lance : python -m pytest tests/test_quality_filter.py -v
"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cell_classifier_core import (  # noqa: E402
    Config, build_bg_map, apply_detection_quality_filter,
    detection_core_snapshot,
)


def _make_pool(shape=(512, 512)):
    """Image synthétique : fond 20 + 2 noyaux brillants + 1 débris sombre."""
    white = np.full(shape, 20, dtype=np.uint8)
    # Vrai noyau 1 (disque brillant, r=6) au (100, 100)
    cv2 = None  # evite la dependance : disques dessines a la main
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    d1 = (xx - 100) ** 2 + (yy - 100) ** 2 <= 36
    white[d1] = 180
    # Vrai noyau 2 au (300, 250)
    d2 = (xx - 300) ** 2 + (yy - 250) ** 2 <= 36
    white[d2] = 160
    # Débris : petit objet de 30 px d'aire, intensité ~ fond (30)
    deb = (xx - 400) ** 2 + (yy - 400) ** 2 <= 9
    white[deb] = 30

    # Pool "manuellement" : simule la sortie de _detect_nuclei_cellpose
    labels = [
        (100, 100, 113, 6),   # noyau 1 (aire ~113)
        (300, 250, 113, 6),   # noyau 2
        (400, 400, 28, 3),    # débris
    ]
    blobs = [(i + 1, a, cx, cy) for i, (cx, cy, a, _r) in enumerate(labels)]
    feats = {
        "area": np.array([113.0, 113.0, 28.0]),
        "circ": np.array([0.9, 0.9, 0.9]),
        "mean_white": np.array([
            float(white[100, 100]),
            float(white[250, 300]),   # white[cy, cx] : noyau 2 à (x=300, y=250)
            float(white[400, 400]),
        ]),
    }
    pool = {
        "nuclei": labels, "blobs": blobs, "feats": feats,
        "n_ws_split": 0, "median_single": 113.0,
        "n_labels_total": 3, "n_area_dropped": 0,
    }
    return white, pool


def test_filter_disabled_keeps_all():
    white, pool = _make_pool()
    cfg = Config()
    cfg.det_rel_white = 0.0
    cfg.min_circularity = 0.0
    cfg.min_area = 20          # sous l'aire du débris (28) : filtre d'aire neutre
    nuclei, blobs, keep = apply_detection_quality_filter(pool, white, cfg)
    assert len(nuclei) == 3
    assert keep.all()


def test_rel_white_rejects_debris():
    white, pool = _make_pool()
    cfg = Config()
    cfg.det_rel_white = 1.5   # noyaux ~160-180 vs fond 20 → 8-9x : passent
    cfg.min_circularity = 0.0
    nuclei, _blobs, keep = apply_detection_quality_filter(pool, white, cfg)
    # Le débris (intensité 30 ≈ fond 20 → rel 1.5) doit être rejeté
    assert len(nuclei) == 2
    assert not keep[2]
    assert keep[0] and keep[1]


def test_min_area_rejects_small_blobs():
    white, pool = _make_pool()
    cfg = Config()
    cfg.det_rel_white = 0.0
    cfg.min_area = 50
    nuclei, _blobs, keep = apply_detection_quality_filter(pool, white, cfg)
    assert len(nuclei) == 2
    assert not keep[2]


def test_circularity_filter():
    white, pool = _make_pool()
    cfg = Config()
    cfg.det_rel_white = 0.0
    cfg.min_circularity = 0.85
    cfg.min_area = 20
    pool["feats"]["circ"] = np.array([0.97, 0.5, 0.9])
    nuclei, _blobs, keep = apply_detection_quality_filter(pool, white, cfg)
    assert len(nuclei) == 2
    assert keep[0] and not keep[1] and keep[2]


def test_core_snapshot_excludes_filter_params():
    cfg = Config()
    snap = detection_core_snapshot(cfg)
    assert "min_area" not in snap
    assert "max_area" not in snap
    assert "min_circularity" not in snap
    assert "det_rel_white" not in snap
    assert "cellpose_diameter" in snap      # param cœur : ré-inférence requise
    assert "cellpose_white_smooth" in snap


def test_core_snapshot_detects_non_filter_changes():
    cfg1, cfg2 = Config(), Config()
    cfg2.cellpose_diameter = 25.0
    assert detection_core_snapshot(cfg1) != detection_core_snapshot(cfg2)

    cfg3 = Config()
    cfg3.det_rel_white = 2.0            # changement filtre seul
    cfg3.min_circularity = 0.3
    assert detection_core_snapshot(cfg1) == detection_core_snapshot(cfg3)
