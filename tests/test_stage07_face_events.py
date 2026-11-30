import pytest

from oscardp.stage07.face_events import (
    detect,
    lip_state,
    matches,
    review_groups,
    rolling_median,
    spans_above,
    state_of,
)

FPS = 25.


def frames(values, column="eyelid", start=10., **extra):
    return [{"track_id": "t", "t": start + k / FPS, "pitch": 0., column: v, **extra} for k, v in enumerate(values)]


def test_rolling_median_ignores_a_short_peak():
    times = [k / FPS for k in range(60)]
    values = [0.] * 60
    values[30:33] = [5., 5., 5.]
    assert max(rolling_median(times, values)) == 0.


def test_speech_state_for_mouth_channels():
    spans = [(1., 2.)]
    assert state_of(1.5, spans, mouth=True) == "speaking"
    assert state_of(2.1, spans, mouth=True) == "edge"
    assert state_of(3., spans, mouth=True) == "silent"
    assert state_of(1.5, spans, mouth=False) == "any"


def test_spans_extend_to_half_threshold_and_merge_short_gaps():
    run = [{"t": k / FPS, "excursion": v} for k, v in enumerate([0, .6, 1.2, .6, .3, 0, 0, 0, 0, .6, 1.1, 0])]
    assert spans_above(run, 1, 1.) == [(1, 3, 2), (9, 10, 10)]
    close = [{"t": k / FPS, "excursion": v} for k, v in enumerate([0, 1.2, 0, 1.3, 0])]
    assert spans_above(close, 1, 1.) == [(1, 3, 3)]


def test_detect_blink_and_long_closure_on_noisy_lids():
    noise = [0.01 * ((k * 7) % 5 - 2) for k in range(150)]
    lids = [0.2 + n for n in noise]
    lids[40:44] = [0.6] * 4  # 0.16 s
    lids[100:116] = [0.6] * 16  # 0.64 s
    events, _ = detect(frames(lids), "eyelid", [], FPS, {})
    assert [e["kind"] for e in events] == ["blink", "eyes_closed"]


def test_detect_brow_raise_not_a_one_frame_spike():
    noise = [0.05 * ((k * 3) % 5 - 2) for k in range(150)]
    brow = [25. + n for n in noise]
    brow[30] = 30.
    brow[80:95] = [27.] * 15
    events, _ = detect(frames(brow, "brow_mm"), "brow_raw", [], FPS, {})
    assert [(e["kind"], e["start_s"]) for e in events] == [("brow_raise", pytest.approx(10. + 80 / FPS, abs=1 / FPS))]


def test_head_marks_match_by_axis():
    nod = {"axes": ["pitch"], "kind": "nod"}
    assert matches(nod, {"kind": "head_nod"}) and matches(nod, {"kind": "head_any"})
    assert not matches(nod, {"kind": "head_tilt"})
    assert matches({"kind": "blink"}, {"kind": "eyes_closed"})


def test_lip_state_compares_with_the_same_actors_other_tracks():
    def track(tid, who, value):
        return [{"character": who, "own_speech": False, "lip_thickness_mm": value}] * 30
    tracks = {"a": track("a", "M", 14.), "b": track("b", "M", 16.), "c": track("c", "M", 15.5),
              "d": track("d", "T", 10.)}
    state = lip_state(tracks, "a")
    assert state["supported"] and state["tracks"] == 3 and state["difference_to_others_median_mm"] == -1.75


def test_overlapping_brow_events_share_a_review_row():
    def event(channel, start, kind="brow_raise"):
        return {"track_id": "t", "channel": channel, "kind": kind, "start_s": start, "end_s": start + 0.5}
    groups = review_groups([event("brow_raw", 1.), event("brow_pitch_corrected", 1.2), event("forehead_wrinkle", 3.),
                            event("eyelid", 1.1, "blink")])
    assert sorted(len(g) for g in groups) == [1, 1, 2]
