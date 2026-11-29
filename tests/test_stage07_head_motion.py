import numpy as np
import pytest

from oscardp.stage07.head_motion import binomial_tail, chance_rate, distance, gaze_link, label, speech_spans


def movement(start=1.0, end=1.3, yaw_sign=1, kind="turn"):
    return {"start": start, "end": end, "peak_t": (start + end) / 2, "yaw_sign": yaw_sign, "type": kind}


def shift(start=1.0, end=1.1, steps=None):
    return {"shift_id": "s", "start_s": start, "end_s": end, "steps_deg": steps or {"gaze": 12.}, "from": "A", "to": "B"}


def test_distance_to_intervals():
    assert distance(0.5, [(0., 1.)]) == 0.
    assert distance(1.2, [(0., 1.), (2., 3.)]) == pytest.approx(0.2)
    assert distance(1.0, []) is None


def test_chance_rate_is_the_share_of_speech_near_a_prominent_syllable():
    assert chance_rate([(0., 1.)], [(0.45, 0.55)]) == pytest.approx(0.3, abs=0.02)
    assert binomial_tail(0, 10, 0.3) == pytest.approx(1.)


def test_gaze_link_needs_time_overlap_and_no_opposite_turn():
    assert gaze_link(movement(), [shift()])[1] == "same"
    assert gaze_link(movement(), [shift(steps={"gaze": -12.})]) is None
    assert gaze_link(movement(), [shift(steps={"pitch": 10.})])[1] == "n/a"
    assert gaze_link(movement(start=3.0, end=3.3), [shift()]) is None  # after the follow window


def test_classes_in_order():
    words, stressed = [(0., 5.)], [(2.0, 2.1)]
    assert label(movement(), [shift()], words, stressed)["cls"] == "gaze_driven"
    assert label(movement(start=1.95, end=2.2), [], words, stressed)["cls"] == "speech_beat"
    assert label(movement(start=3.0, end=3.2), [], words, stressed)["cls"] == "other"  # short, but no prominence
    assert label(movement(start=3.0, end=3.8, kind="nod"), [], words, stressed)["cls"] == "gesture"
    assert label(movement(start=6.0, end=6.3), [], words, stressed)["cls"] == "other"


def test_prominent_syllables_are_loud_content_word_stress():
    phones = [{"label": "AH1", "start": 0.0, "end": 0.1}, {"label": "AE1", "start": 0.2, "end": 0.3},
              {"label": "IY1", "start": 0.4, "end": 0.5}, {"label": "OW1", "start": 0.6, "end": 0.7}]
    words = [{"label": "the", "start": 0.0, "end": 0.15}, {"label": "cat", "start": 0.2, "end": 0.35},
             {"label": "eats", "start": 0.4, "end": 0.55}, {"label": "oats", "start": 0.6, "end": 0.75}]
    alignment = {"utterances": [{"speaker": "Ann", "words": words, "phones": phones}]}
    times = np.arange(0, 1, 0.01)
    rms = np.where((times >= 0.6) & (times < 0.7), 3., 1.)  # "oats" is loudest; "the" is a function word
    spans, prominent = speech_spans(alignment, times, rms)
    assert prominent["ANN"] == [(0.6, 0.7)]
    assert len(spans["ANN"]) == 1  # widened word spans merge
