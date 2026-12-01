"""Checks for the Stage05 audio helpers that do not need Whisper or MFA."""
from oscardp.stage05 import audio

GRID = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 1.2
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1.2
        intervals: size = 2
        intervals [1]:
            xmin = 0
            xmax = 0.25
            text = ""
        intervals [2]:
            xmin = 0.25
            xmax = 0.9
            text = "hello"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 1.2
        intervals: size = 2
        intervals [1]:
            xmin = 0.25
            xmax = 0.4
            text = "HH"
        intervals [2]:
            xmin = 0.4
            xmax = 0.9
            text = "AH0"
'''


def test_parse_textgrid_reads_each_tier():
    tiers = audio.parse_textgrid(GRID)
    assert tiers["words"] == [(0.0, 0.25, ""), (0.25, 0.9, "hello")]
    assert [p[2] for p in tiers["phones"]] == ["HH", "AH0"]


def test_words_go_to_the_cue_containing_their_midpoint():
    cues = [{"cue_id": "srt_000001", "start": 10.0, "end": 11.0}, {"cue_id": "srt_000002", "start": 11.5, "end": 13.0}]
    words = [{"word": "Pass", "start": 0.1, "end": 0.4}, {"word": "the", "start": 0.4, "end": 0.5},
             {"word": "me.", "start": 1.6, "end": 1.9}, {"word": "late", "start": 9.0, "end": 9.2}]
    assert audio.words_for_cues(cues, words, offset=10.0) == {"srt_000001": "Pass the", "srt_000002": "me."}


def test_a_word_just_after_a_cue_goes_to_the_next_cue():
    cues = [{"cue_id": "a", "start": 10.0, "end": 11.0}, {"cue_id": "b", "start": 11.1, "end": 13.0}]
    words = [{"word": "end.", "start": 0.7, "end": 0.95}, {"word": "And", "start": 1.1, "end": 1.2},
             {"word": "gap", "start": 1.0, "end": 1.08}]
    assert audio.words_for_cues(cues, words, offset=10.0) == {"a": "end. gap", "b": "And"}


def test_checked_cues_merge_into_speaker_turns():
    rows = [{"cue_id": "c1", "speaker": "ANNA", "start_s": "1.0", "end_s": "2.0", "verified_text": "The train"},
            {"cue_id": "c2", "speaker": "ANNA", "start_s": "2.3", "end_s": "3.0", "verified_text": "leaves at noon."},
            {"cue_id": "c3", "speaker": "BEN", "start_s": "3.2", "end_s": "4.0", "verified_text": "No."},
            {"cue_id": "c4", "speaker": "ANNA", "start_s": "6.0", "end_s": "7.0", "verified_text": "Fine."}]
    t = audio.turns(rows)
    assert [(x["speaker"], x["cue_ids"], x["text"]) for x in t] == [
        ("ANNA", ["c1", "c2"], "The train leaves at noon."), ("BEN", ["c3"], "No."), ("ANNA", ["c4"], "Fine.")]
    assert t[0]["end"] == 3.0 and t[2]["utterance_id"] == "utt_003"


def test_text_is_normalised_for_the_aligner():
    assert audio.for_aligner("only 12 apples") == "only twelve apples"
    assert audio.for_aligner("a well -known painter") == "a well-known painter"
    assert audio.for_aligner("the CIA said") == "the C I A said"
    assert audio.for_aligner("I am here. OK.") == "I am here. OK."
    assert [audio.number_words(n) for n in (7, 20, 105, 2026)] == [
        "seven", "twenty", "one hundred five", "two thousand twenty-six"]


def test_cues_from_stage02_clip_to_span_and_need_one_speaker():
    from oscardp.stage02.srt import Cue
    stage02 = {"shots": [{"dialogue": [{"srt_indices": [1], "speaker": "TEDDY"},
                                       {"srt_indices": [2], "speaker": "TEDDY"},
                                       {"srt_indices": [2], "speaker": "DON"},
                                       {"srt_indices": [3], "speaker": "MICHELLE", "voice_overlap": True}]}]}
    srt = [Cue(1, 9., 11., "Hello\nthere"), Cue(2, 11., 12., "Both"), Cue(3, 12., 13., "Over"), Cue(4, 20., 21., "Out")]
    cues = audio.cues_from_stage02(stage02, srt, 10., 15.)
    assert [(c["cue_id"], c["speaker"], c["start"], c["text"]) for c in cues] == [
        ("srt_000001", "TEDDY", 10., "Hello there"), ("srt_000002", "Unknown", 11., "Both"),
        ("srt_000003", "Unknown", 12., "Over")]
