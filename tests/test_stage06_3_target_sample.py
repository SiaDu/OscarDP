from oscardp.stage06_3.target_sample import label, segment_rows


def seg(kind, target, start, direction=None):
    return {"kind": kind, "target": target, "direction": direction, "start_s": start, "end_s": start + 1,
            "track_id": "t", "segment_id": f"t_{start}", "channel": "gaze", "margin_deg": 5.0}


def test_segment_rows_keep_targeted_holds_and_group_them_by_partner():
    doc = {"lookers": [{"shot_id": "s", "character": "MICHELLE", "partner": "TEDDY", "segments": [
        seg("HOLD", "TEDDY", 0), seg("SHIFT", None, 1), seg("HOLD", "DON", 2), seg("HOLD", None, 3),
        seg("LIDS", "AWAY", 4, "DOWN_OR_CLOSED"), seg("HOLD", "AWAY", 5, "LEFT")]}]}
    rows = segment_rows(doc)
    assert [(r["group"], r["target"]) for r in rows] == [
        ("partner", "TEDDY"), ("other_person", "DON"), ("away", "AWAY"), ("away", "AWAY")]
    assert label("s03", rows[3]) == "s03  MICHELLE -> AWAY LEFT"
    assert label("s01", rows[0]) == "s01  MICHELLE -> TEDDY"
