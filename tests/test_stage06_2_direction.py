import math

import pytest

from oscardp.stage06_2.direction import (
    A_HEAD,
    K_DEG,
    LIDS_S,
    add_gaze,
    find_shifts,
    head_angles,
    iris_offset,
    iris_x,
    segment,
    series,
    steps,
)

DT = 1 / 24


def frame(i, gaze=None, head=0., pitch=0., lids="open"):
    eyes = {} if gaze is None else {"left": gaze, "right": gaze}
    return {"global_frame_index": i, "parquet_row": i, "t": i * DT, "next_t": (i + 1) * DT, "eyes": eyes,
            "head_yaw": head, "head_pitch": pitch, "aperture": 0.4, "lids": lids}


def test_head_angles_follow_camera_axes():
    yaw, pitch = head_angles([math.sin(math.radians(30)), 0., -math.cos(math.radians(30))])
    assert yaw == pytest.approx(30) and pitch == pytest.approx(0)
    assert head_angles([0., 0.5, -0.5])[1] == pytest.approx(45)  # + is downward


def test_one_eye_is_shifted_by_half_the_left_right_offset():
    frames = [{"eyes": {"left": 0.5, "right": 0.6}} for _ in range(10)]
    offset = iris_offset(frames)
    assert offset == pytest.approx(-0.1)
    assert iris_x({"left": 0.5}, offset) == pytest.approx(0.55)
    assert iris_x({"right": 0.6}, offset) == pytest.approx(0.55)
    assert iris_x({"left": 0.5}, None) is None


def test_a_step_gives_one_shift_landing_on_the_new_plateau():
    frames = [frame(i, gaze=0.5 if i < 20 else 0.65) for i in range(40)]
    add_gaze(frames)
    found = steps(frames, series(frames, "gaze_yaw"))
    assert len(found) == 1
    first, landing, step = found[0]
    assert landing == 20 and first <= 20 and step == pytest.approx(0.15 * math.degrees(30 / 11))


def test_small_wobble_is_no_shift():
    frames = [frame(i, gaze=0.5 + 0.02 * (i % 3)) for i in range(40)]
    add_gaze(frames)
    assert steps(frames, series(frames, "gaze_yaw")) == []


def test_head_turn_with_steady_gaze_is_no_shift():
    # the eyes stay on target while the head turns 20°: iris x moves to keep gaze yaw constant
    frames = []
    for i in range(40):
        head = 0. if i < 20 else 20.
        x = 0.5 - A_HEAD * head / K_DEG
        frames.append(frame(i, gaze=x, head=head))
    add_gaze(frames)
    assert find_shifts(frames) == []


def test_long_closure_is_lids_and_short_one_is_a_blink():
    n_long = math.ceil(LIDS_S / DT) + 2
    frames = [frame(i, gaze=0.5) for i in range(20)]
    frames += [frame(20 + i, lids="closed") for i in range(n_long)]
    frames += [frame(20 + n_long + i, gaze=0.5) for i in range(20)]
    frames += [frame(40 + n_long + i, lids="closed") for i in range(4)]
    frames += [frame(44 + n_long + i, gaze=0.5) for i in range(20)]
    add_gaze(frames)
    segments, _, blinks = segment(frames, "t")
    assert [s["kind"] for s in segments] == ["HOLD", "LIDS", "HOLD"]
    assert len(blinks) == 1
