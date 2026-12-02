from oscardp.stage06_3.review_labels import build, parse_label


def test_free_text_labels_become_gaze_label_pieces():
    assert parse_label("TEDDY -> AWAY DOWN(HER PLATE ON TABLE)")[:3] == ("HOLD", None, "DOWN")
    assert parse_label("TED-MI")[:3] == ("HOLD", "MICHELLE", None)
    assert parse_label("MI_TED")[:3] == ("HOLD", "TEDDY", None)
    assert parse_label("MI-AWAY_SMALL_DOWN_AND_SMALL_LEFT")[2] == "DOWN"
    assert parse_label("TED-AWAR_SMALL_LEFT")[2] == "LEFT"
    assert parse_label("SHIFT+BLINK") == ("MOVE", None, None, None, True)
    assert parse_label("HALF_BLINK")[0] == "BLINK"
    assert parse_label("MIC-DON")[:3] == ("HOLD", "DON", None)
    assert parse_label("DON-MIC")[:3] == ("HOLD", "MICHELLE", None)
    assert parse_label("  ") is None


def test_rows_become_one_track_per_labelled_shot():
    rows = [{"shot_id": "shot_000001", "start_s": "1.0", "end_s": "3.0", "lookers": "TEDDY (partner MICHELLE)",
             "human_misses": "1.0-1.5 TED-MI\n1.5-1.7 SHIFT\n1.70-3.0TEDDY->AWAY_DOWN(HIS PLATE)\n2.9-3.0"},
            {"shot_id": "shot_000002", "start_s": "3.0", "end_s": "4.0", "lookers": "", "human_misses": ""}]
    shots, tracks = build(rows)
    assert [s["shot_id"] for s in shots] == ["shot_000001", "shot_000002"]
    assert len(tracks) == 1 and tracks[0]["character"] == "TEDDY"
    assert [(s["kind"], s["target"], s["form"], s["start_s"]) for s in tracks[0]["segments"]] == [
        ("HOLD", "MICHELLE", None, 1.0), ("MOVE", None, None, 1.5), ("HOLD", None, "DOWN", 1.7)]
