from oscardp.stage06_3.shot_review import looker_spans, red_summary


def seg(kind, target, start, end, direction=None):
    return {"kind": kind, "target": target, "direction": direction, "start_s": start, "end_s": end}


def test_spans_cover_the_shot_merge_equal_labels_and_mark_non_partner_targets():
    looker = {"character": "TEDDY", "partner": "MICHELLE", "segments": [
        seg("HOLD", "MICHELLE", 1, 2), seg("HOLD", "MICHELLE", 2, 3), seg("SHIFT", None, 3, 3.2),
        seg("HOLD", "AWAY", 3.2, 4, "UP")]}
    spans = looker_spans(looker, 0, 5)
    assert spans == [(0, 1, "TEDDY  no track", False), (1, 3, "TEDDY -> MICHELLE", False),
                     (3, 3.2, "TEDDY  shift", False), (3.2, 4, "TEDDY -> AWAY UP", True),
                     (4, 5, "TEDDY  no track", False)]
    assert red_summary([spans]) == "3.20-4.00 TEDDY -> AWAY UP"


def test_lookers_without_partner_are_not_judged():
    looker = {"character": "DON", "partner": None, "segments": [seg("HOLD", None, 0, 1)]}
    assert looker_spans(looker, 0, 1) == [(0, 1, "DON  not judged (no partner)", False)]
