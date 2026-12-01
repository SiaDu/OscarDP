from oscardp.stage07.event_sample import draw, group_of


def row(channels, start):
    return {"channels": channels, "start_s": start}


def test_group_of_uses_any_channel_of_the_row():
    assert group_of(row("eyelid", 0)) == "eyelid"
    assert group_of(row("brow_raw+forehead_wrinkle", 0)) == "brow"
    assert group_of(row("lip_thickness", 0)) == "mouth"


def test_draw_is_fixed_by_seed_capped_and_time_ordered():
    rows = [row("eyelid", t) for t in range(10)] + [row("protrusion", t) for t in range(2)]
    a, b = draw(rows, 3, seed=1), draw(rows, 3, seed=1)
    assert a == b
    assert a["eyelid"][0] == 10 and len(a["eyelid"][1]) == 3
    assert [r["start_s"] for r in a["eyelid"][1]] == sorted(r["start_s"] for r in a["eyelid"][1])
    assert a["mouth"] == (2, rows[10:]) and a["brow"] == (0, [])
