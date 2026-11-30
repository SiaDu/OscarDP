import numpy as np
import pytest

from oscardp.stage07.face_regions import anisotropy, articulation_fit, crop, forehead_patch, measures, pitch_fit


def face(n=1):
    lmk = np.zeros((n, 68, 3))
    lmk[:, [19, 20, 23, 24], 1] = 30.
    lmk[:, [36, 39, 42, 45], 1] = 5.
    lmk[:, 33, 1], lmk[:, 51, 1], lmk[:, 62, 1], lmk[:, 66, 1], lmk[:, 57, 1] = -20., -35., -40., -42., -48.
    lmk[:, 48, :2], lmk[:, 54, :2] = (-25., -45.), (25., -45.)
    lmk[:, [51, 57], 2] = 10.
    return lmk


def test_measures_on_a_synthetic_face():
    m = {k: float(v[0]) for k, v in measures(face()).items()}
    assert m["brow_mm"] == 25. and m["upper_lip_mm"] == 15. and m["width_mm"] == 50.
    assert m["corner_lift_mm"] == -25. and m["protrusion_mm"] == 10.
    assert m["lip_thickness_mm"] == pytest.approx(np.hypot(5., 10.) + np.hypot(6., 10.))  # lip centres sit 10 mm forward


def test_smile_lifts_the_corners_and_pressing_thins_the_lips():
    lmk = face(2)
    lmk[1, [48, 54], 1] += 2.
    lmk[1, 51, 1] -= 1.
    m = measures(lmk)
    assert m["corner_lift_mm"][1] - m["corner_lift_mm"][0] == pytest.approx(2.)
    assert m["lip_thickness_mm"][1] < m["lip_thickness_mm"][0]


def test_pitch_fit_removes_the_linear_pitch_term_and_keeps_the_level():
    pitch = np.linspace(0., 20., 50)
    raise_ = np.where((pitch > 9) & (pitch < 11), 2., 0.)
    corrected, fit = pitch_fit(25. - 0.1 * pitch + raise_, pitch)
    assert fit["slope_mm_per_deg"] == pytest.approx(-0.1, abs=0.02)
    assert np.median(corrected) == pytest.approx(25. - 0.1 * np.median(pitch), abs=0.1)
    assert corrected[(pitch > 9) & (pitch < 11)].mean() - np.median(corrected) > 1.5


def test_articulation_fit_finds_lag_gain_and_offset():
    fps, start = 25., 100.
    pred = np.sin(np.arange(500) / 3.)
    t = start + np.arange(100, 400) / fps
    y = 2. + 1.5 * np.interp(t - 0.04, start + np.arange(500) / fps, pred)
    fit = articulation_fit(pred, start, fps, t, y)
    assert fit["lag_s"] == pytest.approx(-0.04) and fit["gain"] == pytest.approx(1.5, abs=0.01)
    assert fit["offset_mm"] == pytest.approx(2., abs=0.01)


def test_horizontal_wrinkles_raise_anisotropy():
    rows = np.zeros((40, 40), np.uint8)
    rows[::4] = 200
    assert anisotropy(rows) > 5
    assert anisotropy(rows.T) < 0.2


def test_crop_and_patch_sit_above_the_brows():
    pts = np.zeros((68, 2), np.float32) + (500., 500.)
    pts[36:42, 0], pts[42:48, 0] = 450., 550.
    pts[17:27, 1] = 450.
    box = crop([pts], 1920, 1080)
    assert all(v % 2 == 0 for v in box) and box[1] < 450 - 0.45 * 100
    x0, y0, x1, y1 = forehead_patch(pts, 100.)
    assert y1 < 450 and y0 == 405 and x1 - x0 == 90
