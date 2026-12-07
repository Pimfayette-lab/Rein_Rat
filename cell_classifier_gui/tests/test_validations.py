"""Les validations manuelles survivent aux redétections et ne glissent jamais
sur un autre noyau (bugs G1 à G4 de AUDIT_METHODE_2026-12.md)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.cell_classifier_core as c  # noqa: E402

CZI = "image_a.czi"


def _corr(x, y, green=True, czi=CZI):
    return c.Correction(gt_green=green, gt_red=False, gt_blue=False,
                        was_prediction_correct=False, corrected=True,
                        validated_at="", czi=czi, x=x, y=y)


def _data(centres, czi=CZI, scale=2.0):
    """Détection synthétique, au format de load_and_detect()."""
    cfg = c.Config(czi_path=czi)
    zero = np.zeros((200, 200), dtype=np.uint8)
    return {
        "W": 200, "H": 200, "white_u8": zero, "green_u8": zero, "red_u8": zero,
        "blue_u8": zero, "composite": np.zeros((200, 200, 3), dtype=np.uint8),
        "nuclei": [(x, y, 60, 4) for x, y in centres], "n_ws_split": 0,
        "blobs": [], "median_single": 60.0, "native_scale": scale,
        "slow_params": c.slow_params_snapshot(cfg),
    }


def test_attach_follows_position_not_index():
    nuclei = [(90, 90), (10, 10), (50, 50)]
    attached, rest = c.attach_corrections([_corr(20, 20), _corr(100, 100)], nuclei, 2.0, CZI)
    assert set(attached) == {1, 2} and not rest
    assert attached[1].x == 20


def test_attach_never_moves_to_a_neighbour_or_another_image():
    far, other = _corr(60, 60), _corr(20, 20, czi="image_b.czi")
    # deux validations pour un seul noyau (fusion) : la seconde attend
    first, second = _corr(20, 20), _corr(24, 20)
    attached, rest = c.attach_corrections(
        [far, other, second, first], [(10, 10), (15, 10)], 2.0, CZI, tol_px=12)
    assert attached[0] is first
    assert far in rest and other in rest
    assert len(attached) + len(rest) == 4


def test_save_load_keeps_anchor(tmp_path):
    path = str(tmp_path / "v.json")
    c.save_corrections(path, {3: _corr(20, 30), -1: _corr(1, 2)})
    loaded, _meta = c.load_corrections(path)
    assert (loaded[3].czi, loaded[3].x, loaded[3].y) == (CZI, 20, 30)
    assert loaded[-1].x == 1


def test_run_applies_corrections_to_the_right_nucleus(tmp_path):
    data = _data([(90, 90), (10, 10)])
    cfg = c.Config(czi_path=CZI)
    stale_index = {0: _corr(20, 20)}  # index issu d'une ancienne détection
    result = c.run(cfg, argparse.Namespace(self_train=False, model_path=""),
                   output_dir=str(tmp_path), cached=data, corrections=stale_index)
    assert [r[2] for r in result["results"]] == [False, True]
    assert set(result["corrections"]) == {1}


@pytest.fixture
def app():
    tkinter = pytest.importorskip("tkinter")
    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip("pas d'affichage")
    root.withdraw()
    import gui
    instance = gui.CellClassifierGUI(root)
    instance.czi_path.set(CZI)
    yield instance
    root.destroy()


def test_gui_sliders_and_buttons_keep_detection_valid(app):
    app._set_detection(_data([(10, 10)]))
    app._on_thresh_changed("green_thresh", "80")
    app._apply_color_preset("boost_blue")
    assert app.cache_stale is False
    app.vars["red_thresh"][0].set("77")
    assert app._thresh_vars["red_thresh"].get() == 77


def test_gui_redetection_and_file_change_keep_validations(app):
    app._set_detection(_data([(10, 10), (90, 90)]))
    app.corrections = {0: _corr(20, 20)}
    app._set_detection(_data([(90, 90), (10, 10)]))          # redétection
    assert set(app.corrections) == {1}
    app.czi_path.set("image_b.czi")                          # saisie au clavier
    assert app.cached_data is None and not app.corrections
    app._set_detection(_data([(10, 10)], czi="image_b.czi"))
    assert not app.corrections and len(app.pending_corrections) == 1
    app.czi_path.set(CZI)                                    # retour
    app._set_detection(_data([(10, 10)]))
    assert set(app.corrections) == {0} and not app.pending_corrections


def test_gui_adopts_run_predictions(app):
    data = _data([(10, 10)])
    ml_prediction = [(10, 10, False, True, False, 4)]
    app._adopt_run_result({"data": data, "raw_results": ml_prediction})
    assert app.cached_data is data
    assert app.raw_results == ml_prediction
