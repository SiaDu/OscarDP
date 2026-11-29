"""Checks for the Stage05 FLAME driver that do not need Pixel3DMM."""
import math

import numpy as np
import pytest

from oscardp.stage05 import flame as fl


def rot(pitch, yaw, roll):
    a, b, c = (math.radians(v) for v in (pitch, yaw, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def test_crop_box_is_square_even_and_inside_the_frame():
    x, y, side = fl.crop_box([(1500, 40), (1600, 160)], 1620, 1080)
    assert side == 240 and x % 2 == y % 2 == 0  # 120 px landmark box widened by half its size on each side
    assert (x, y) == (1380, 0)  # pushed inside at the top and right edges
    assert fl.crop_box([(0, 0), (5000, 5000)], 1620, 1080)[2] == 1080


def test_rotation_6d_and_euler_round_trip():
    m = rot(12., -20., 5.)
    d6 = np.concatenate([m[0], m[1]])  # rows b1, b2
    assert np.allclose(fl.rotation_6d(d6), m)
    assert fl.euler_zyx(m) == pytest.approx((12., -20., 5.))
    assert np.allclose(fl.rotation_6d(np.array([1., 0, 0, 0, 1, 0])), np.eye(3))


def test_collect_maps_checkpoints_to_source_frames(tmp_path):
    torch = pytest.importorskip("torch")
    (tmp_path / "checkpoint").mkdir()
    m = rot(10., 0., 0.)
    for i in range(2):
        torch.save({"flame": {"exp": torch.full((1, 100), float(i)), "shape": torch.zeros(1, 300),
                              "jaw": torch.tensor([[1., 0, 0, 0, 1, 0]]), "neck": torch.tensor([[1., 0, 0, 0, 1, 0]]),
                              "eyes": torch.zeros(1, 12), "eyelids": torch.zeros(1, 2), "t": torch.zeros(1, 3),
                              "R_rotation_matrix": torch.tensor(m[None], dtype=torch.float32)},
                    "camera": {"fl": torch.tensor([[2.]]), "pp": torch.tensor([[0., 0.]])}},
                   tmp_path / "checkpoint" / f"{i:05d}.frame")
    frames = [{"frame_index": i, "global_frame_index": 100 + i, "movie_timestamp_sec": 10. + i / 24} for i in range(2)]
    rows, shape = fl.collect(tmp_path, frames, "shot_1", "shot_1_track_001", "ANNA")
    assert [r["global_frame_index"] for r in rows] == [100, 101] and rows[1]["exp_000"] == 1.
    assert rows[0]["head_pitch_deg"] == pytest.approx(10., abs=1e-4) and shape.shape == (300,)
    with pytest.raises(ValueError, match="fitted frames"):
        fl.collect(tmp_path, frames[:1], "shot_1", "shot_1_track_001", "ANNA")
