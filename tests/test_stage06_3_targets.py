import pytest

from oscardp.stage06_3.targets import AWAY, assign, bearing, evaluate, expected_offsets, label_segment, mode, tolerances

LAYOUT = {"people": [{"person": "A", "position": [0.2, 0.5], "facing_to": "B"},
                     {"person": "B", "position": [0.8, 0.5], "facing_to": "A"},
                     {"person": "C", "position": [0.6, 0.3], "facing_to": "UNKNOWN"}]}


def test_bearing_uses_the_plan_convention():
    # plan y points down, so C (smaller y) is on A's left when A faces B
    assert bearing([0.2, 0.5], [0.8, 0.5], [0.6, 0.3]) == pytest.approx(-26.57, abs=0.01)


def test_expected_offsets_mirror_the_looker_side_into_the_image():
    assert expected_offsets(LAYOUT, "A") == ("B", {"B": 0.0, "C": pytest.approx(26.57, abs=0.01)})
    assert expected_offsets(LAYOUT, "B") == ("A", {"A": 0.0, "C": pytest.approx(-45, abs=0.01)})
    assert expected_offsets(LAYOUT, "C") == (None, None)


def test_tolerance_is_half_the_gap_at_most_fifteen():
    assert tolerances({"B": 0., "C": 27.}) == {"B": 13.5, "C": 13.5}
    assert tolerances({"A": 0., "C": -45.}) == {"A": 15., "C": 15.}


def test_assign_nearest_person_else_away_on_the_looker_side():
    offsets = {"B": 0., "C": 27.}
    tol = tolerances(offsets)
    assert assign(5, offsets, tol)[0] == "B"
    assert assign(25, offsets, tol)[0] == "C"
    assert assign(45, offsets, tol)[:2] == (AWAY, "LEFT")  # image right is the looker's left
    assert assign(-20, offsets, tol)[:2] == (AWAY, "RIGHT")


def test_mode_is_the_held_direction():
    assert mode([0., 0.5, 30.], [2., 2., 1.]) == pytest.approx(0.25, abs=0.3)


def test_lids_and_pitch_are_away():
    anchors = {"gaze": {"deg": 0.}, "head": {"deg": 0.}, "pitch": {"deg": 0.}}
    seg = {"segment_id": "s", "start_s": 0., "end_s": 1.}
    assert label_segment({**seg, "kind": "LIDS"}, anchors, {"B": 0.}, {"B": 15.})["direction"] == "DOWN_OR_CLOSED"
    down = label_segment({**seg, "kind": "HOLD", "gaze_yaw_deg": 0., "head_pitch_deg": 20.}, anchors, {"B": 0.},
                         {"B": 15.})
    assert (down["target"], down["direction"]) == (AWAY, "DOWN")


def test_evaluate_counts_moves_and_seconds():
    lookers = [{"shot_id": "s1", "character": "A", "shifts": [{"start_s": 1.0, "end_s": 1.1}],
                "segments": [{"kind": "HOLD", "start_s": 0., "end_s": 1., "target": "B", "channel": "gaze"},
                             {"kind": "HOLD", "start_s": 1.1, "end_s": 2., "target": "B", "channel": "gaze"}]}]
    labels = {"tracks": [{"shot_id": "s1", "character": "A", "status": "annotated", "segments": [
        {"kind": "HOLD", "start_s": 0., "end_s": 1., "target": "B", "form": None},
        {"kind": "MOVE", "start_s": 1., "end_s": 1.1, "target": "C", "form": None},
        {"kind": "HOLD", "start_s": 1.1, "end_s": 2., "target": "C", "form": None}]}]}
    report = evaluate(lookers, labels, ["A", "B", "C"])
    assert report["move_detection"]["found_by_machine_shift"] == 1
    person = report["hold_target_by_time"]["person"]
    assert person["seconds_predicted"] == pytest.approx(1.9) and person["accuracy"] == pytest.approx(0.526, abs=1e-3)
