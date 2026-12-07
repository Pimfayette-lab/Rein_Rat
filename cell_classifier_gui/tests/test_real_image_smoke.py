"""Test d'integration sur VRAIE image (CZI de reference).

Smoke test de la chaine complete load_and_detect -> detect_nuclei ->
classify_and_render, en mode watershed (sans GPU, sans Cellpose) et avec
une image volontairement reduite (max_dim=2048) pour rester rapide
(~1-2 min au lieu de ~15).

Lancement a la demande :
    python -m pytest tests/test_real_image_smoke.py -v -m real_image
(skipped automatiquement si le CZI de reference est absent de la machine).
"""
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cell_classifier_core import (  # noqa: E402
    Config, load_and_detect, classify_and_render, summarize_counts,
    apply_detection_quality_filter,
)

REF_CZI = (Path.home() / "Documents" / "MAIA" / "Rein_de_rat" /
           "transfer_13310902_files_08a049aa" /
           "2021_05_18__0969gtAQP2nov_rbAE1Original.czi")

pytestmark = pytest.mark.real_image


@pytest.fixture(scope="module")
def real_data():
    if not REF_CZI.exists():
        pytest.skip(f"CZI de reference absent : {REF_CZI}")
    cfg = Config()
    cfg.czi_path = str(REF_CZI)
    cfg.detection_method = "watershed"
    cfg.max_dim = 2048            # rapide (~2 min) — smoke test seulement
    t0 = time.time()
    data = load_and_detect(cfg)
    print(f"\n[smoke] load_and_detect : {time.time() - t0:.1f}s, "
          f"{len(data['nuclei'])} noyaux, image "
          f"{data['white_u8'].shape[1]}x{data['white_u8'].shape[0]}")
    return cfg, data


def test_load_and_detect_structure(real_data):
    cfg, data = real_data
    for key in ("white_u8", "green_u8", "red_u8", "blue_u8",
                "nuclei", "native_scale", "W", "H"):
        assert key in data, f"cle manquante dans load_and_detect : {key}"
    assert data["white_u8"].ndim == 2
    assert len(data["nuclei"]) > 0, "aucun noyau detecte sur l'image de ref"
    # invariants de forme du pool
    for n in data["nuclei"]:
        cx, cy, area, r_est = n
        assert 0 <= cx < data["W"] and 0 <= cy < data["H"]
        assert area > 0 and r_est > 0


def test_classify_and_render_on_real(real_data):
    cfg, data = real_data
    t0 = time.time()
    result = classify_and_render(cfg, data)
    print(f"\n[smoke] classify_and_render : {time.time() - t0:.1f}s")
    res = result["results"]
    assert len(res) == len(data["nuclei"])
    counts = summarize_counts(res)
    assert counts["total"] == len(res)
    parts = ["unclassified", "only_green", "only_red", "only_blue",
             "green_red", "green_blue", "red_blue", "all_three"]
    assert sum(counts[k] for k in parts) == counts["total"]
    # des visuals annotées présentes
    assert result["visuals"], "aucune image annotee produite"
    print(f"[smoke] comptages : vert={counts['green']} "
          f"rouge={counts['red']} bleu={counts['blue']} "
          f"non-classes={counts['unclassified']}")


def test_quality_filter_on_real_pool(real_data):
    """Le filtre qualite R1 doit reduire sans jamais etre negatif."""
    cfg, data = real_data
    n_before = len(data["nuclei"])
    nuclei, blobs, keep = apply_detection_quality_filter(
        data["detection_pool"], data["white_u8"], cfg
    ) if data.get("detection_pool") is not None else (None, None, None)
    if nuclei is None:
        pytest.skip("watershed : pool non fourni (documente, limite L2)")
    n_after = len(nuclei)
    print(f"\n[smoke] filtre qualite : {n_before} -> {n_after} noyaux")
    assert 0 <= n_after <= n_before
