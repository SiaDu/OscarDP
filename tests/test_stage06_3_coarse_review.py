import pytest

from oscardp.stage06_3.coarse_review import ranges, row_segments
from oscardp.stage06_3.score import score


def row(not_looking="", unsure="", other="DON"):
    return {"shot_id": "shot_000686", "looker": "MICHELLE", "other": other, "start_s": "10", "end_s": "20",
            "not_looking": not_looking, "unsure": unsure}


def test_ranges_read_directions_names_and_separators():
    assert ranges("12.5-13.1 down; 15-16\n17 - 18.2 ted") == [(12.5, 13.1, "DOWN"), (15.0, 16.0, None),
                                                               (17.0, 18.2, "TEDDY")]
    with pytest.raises(ValueError):
        ranges("13-12")


def test_row_is_partner_minus_not_looking_minus_unsure():
    segs = row_segments(row("12-13 DOWN; 15-16 TEDDY", "18-19"))
    assert [(s["start_s"], s["end_s"], s["target"], s["form"]) for s in segs] == [
        (10, 12, "DON", None), (12, 13, None, "DOWN"), (13, 15, "DON", None), (15, 16, "TEDDY", None),
        (16, 18, "DON", None), (19, 20, "DON", None)]
    with pytest.raises(ValueError):
        row_segments(row(other=""))


def test_coarse_labels_merge_down_into_away():
    labels = {"granularity": "coarse", "tracks": [{"shot_id": "s", "character": "MICHELLE", "status": "annotated",
              "segments": [{"kind": "HOLD", "start_s": 0, "end_s": 1, "target": None, "form": None}]}]}
    lookers = [{"shot_id": "s", "character": "MICHELLE",
                "segments": [{"start_s": 0, "end_s": 1, "target": "AWAY", "direction": "DOWN"}]}]
    assert score(labels, lookers)["overall"]["strict"] == 1.0
    assert score({**labels, "granularity": None}, lookers)["overall"]["strict"] == 0.0
