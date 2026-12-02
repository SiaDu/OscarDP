import pytest

from oscardp.stage06_3.score import score


def hold(start, end, target=None, form=None, kind="HOLD"):
    return {"kind": kind, "start_s": start, "end_s": end, "target": target, "form": form}


def test_scores_hold_time_only_and_maps_table_to_down():
    labels = {"tracks": [{"shot_id": "s", "character": "TEDDY", "status": "annotated", "segments": [
        hold(0, 1, "MICHELLE"), hold(1, 1.5, kind="MOVE"), hold(1.5, 2.5, form="DOWN"), hold(2.5, 3, form="LEFT")]}]}
    lookers = [{"shot_id": "s", "character": "TEDDY", "segments": [
        {"start_s": 0, "end_s": 0.5, "target": "MICHELLE"}, {"start_s": 0.5, "end_s": 1.5, "target": "DON"},
        {"start_s": 1.5, "end_s": 2.5, "target": "TABLE"}, {"start_s": 2.5, "end_s": 3, "target": None}]}]
    r = score(labels, lookers)
    assert r["overall"]["hold_s"] == pytest.approx(2.5, abs=0.02)
    assert r["overall"]["coverage"] == pytest.approx(0.8, abs=0.01)
    assert r["overall"]["accuracy"] == pytest.approx(0.75, abs=0.01)
    assert r["by_human_class"]["down"]["strict"] == pytest.approx(1.0)
    assert r["by_human_class"]["away"]["coverage"] == 0
