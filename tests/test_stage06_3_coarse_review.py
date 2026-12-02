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


def test_yes_is_the_whole_shot():
    assert [(s["start_s"], s["end_s"], s["target"]) for s in row_segments(row("YES"))] == [(10, 20, None)]
    assert [(s["start_s"], s["end_s"], s["target"]) for s in row_segments(row("NO"))] == [(10, 20, "DON")]


def test_fine_notes_win_over_columns(tmp_path):
    import csv
    import json
    from types import SimpleNamespace

    from oscardp.stage06_3.coarse_review import COLUMNS, labels as freeze
    review = tmp_path / "coarse_review_001"
    review.mkdir()
    (review / "coarse_review.json").write_text(json.dumps({"movie_id": "m", "sequence_id": "seq"}))
    rows = [{**row("HALF?"), "clip": "", "notes": "10-12 MIC-DON\n12-12.3 SHIFT+BLINK\n12.3-20 MIC-AWAY_DOWN(GUN)"},
            {**row("YES", "eye closed or away_right"), "looker": "DON", "other": "MICHELLE", "clip": "", "notes": ""}]
    with (review / "coarse_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    freeze(SimpleNamespace(review=review, output_dir=tmp_path / "labels_001"))
    doc = json.loads((tmp_path / "labels_001" / "gaze_labels.json").read_text())
    fine, coarse = doc["tracks"]
    assert doc["granularity"] == "mixed" and fine["granularity"] == "fine" and coarse["granularity"] == "coarse"
    assert [(s["kind"], s["target"], s["form"]) for s in fine["segments"]] == [
        ("HOLD", "DON", None), ("MOVE", None, None), ("HOLD", None, "DOWN")]
    assert coarse["sheet_columns"] == "not_looking: YES; unsure: eye closed or away_right"
    rows[0]["notes"] = "10-12 DON-MIC"
    with pytest.raises(ValueError):
        from oscardp.stage06_3.review_labels import parse_lines
        parse_lines(rows[0]["notes"].splitlines(), "k", "MICHELLE")


def test_coarse_flag_merges_fine_tracks():
    labels = {"granularity": "fine", "tracks": [{"shot_id": "s", "character": "MICHELLE", "status": "annotated",
              "segments": [{"kind": "HOLD", "start_s": 0, "end_s": 1, "target": None, "form": "DOWN"}]}]}
    lookers = [{"shot_id": "s", "character": "MICHELLE",
                "segments": [{"start_s": 0, "end_s": 1, "target": "AWAY", "direction": "LEFT"}]}]
    assert score(labels, lookers)["overall"]["strict"] == 0.0
    assert score(labels, lookers, coarse=True)["overall"]["strict"] == 1.0
