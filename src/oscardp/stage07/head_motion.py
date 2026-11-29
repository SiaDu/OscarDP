"""Stage07 head-motion decomposition: each head movement is a gaze-driven turn, a speech beat, a gesture or other.

Head pose comes from the Stage05 FLAME fit where a track has one, otherwise from OpenFace (Stage06.2 v2 head yaw
and pitch, OpenFace roll). Axes: yaw + toward image right, pitch + down. Movements are found as in
`face_head` (departures from a ±1 s rolling median, thresholds from each track's own jitter), but over the whole
track and without human labels. Each movement goes to the first class it fits:

1. gaze_driven: overlaps a Stage06.3 v2 gaze shift of the same person, from GAZE_LEAD_S before the shift to
   HEAD_FOLLOW_S after landing, and does not turn against it (yaw signs agree when both have yaw).
2. speech_beat: during the person's own aligned speech, shorter than BEAT_MAX_S, peaking within BEAT_ALIGN_S of a
   prominent syllable: a primary-stressed vowel (MFA) of a content word whose peak energy is in the speaker's top
   third. (All stressed vowels are too dense: two thirds of speech time lies within 0.1 s of one.) A chance rate is
   reported: the share of own-speech time that lies that close.
3. gesture: a nod, shake or tilt.
4. other: turns, pitch shifts and short movements that fit none of the above.
"""

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.inputs import read

from .face_head import (
    AXES,
    BEAT_ALIGN_S,
    BEAT_MAX_S,
    HEAD_FOLLOW_S,
    MIN_HEAD_DEG,
    NOISE_FACTOR,
    SEMANTIC,
    SPEECH_MARGIN_S,
    classify,
    excursions,
    head_noise,
    merge_axes,
    movement_type,
    rms_envelope,
    runs,
    union,
)

VERSION = "stage07.head_motion.v1"
GAZE_LEAD_S = 0.2  # the head may start a little before the eyes
CLASSES = ("gaze_driven", "speech_beat", "gesture", "other")
REVIEW_OTHER = 8  # random "other" movements added to the review sheet
PLAY_OFFSET_S = 1432.014  # movie time of 0 s in the seq_006 review video (`pilot_006`)
PROMINENT_SHARE = 1 / 3  # loudest share of a speaker's content-word stressed vowels
FUNCTION_WORDS = frozenset(
    "a an the and or but if so of to in on at by for with from as into than that this these those it its i me my you "  # noqa: SIM905
    "your he him his she her we us our they them their is am are was were be been being do does did have has had will "
    "would can could shall should may might must not no yes oh okay just there here what who which when where how all "
    "some any then up out about".split())


def flame_pose(path):
    """{track_id: [(t, pitch, yaw, roll)]} from a Stage05 FLAME run."""
    out = defaultdict(list)
    cols = ["track_id", "movie_timestamp_sec", "head_pitch_deg", "head_yaw_deg", "head_roll_deg"]
    for r in pq.read_table(path, columns=cols).to_pylist():
        out[r["track_id"]].append((r["movie_timestamp_sec"], r["head_pitch_deg"], r["head_yaw_deg"], r["head_roll_deg"]))
    return out


def openface_pose(direction_rows, eye_path):
    """(t, pitch, yaw, roll) from Stage06.2 v2 head direction and OpenFace roll (sign flipped to FLAME's)."""
    roll = {r["parquet_row"]: r["pose_Rz"] for r in pq.read_table(eye_path, columns=["parquet_row", "pose_Rz"]).to_pylist()}
    out = []
    for r in direction_rows:
        if r["head_yaw_deg"] is not None and roll.get(r["parquet_row"]) is not None:
            out.append((r["movie_timestamp_sec"], r["head_pitch_deg"], r["head_yaw_deg"],
                        -math.degrees(roll[r["parquet_row"]])))
    return out


def speech_spans(alignment, times, rms):
    """Per speaker: own speech (word spans widened by SPEECH_MARGIN_S, merged) and prominent-syllable intervals."""
    words, candidates = defaultdict(list), defaultdict(list)
    for u in alignment["utterances"]:
        who = u["speaker"].upper()
        words[who] += [(w["start"] - SPEECH_MARGIN_S, w["end"] + SPEECH_MARGIN_S) for w in u["words"]]
        for w in u["words"]:
            if w["label"].lower().strip("'") in FUNCTION_WORDS:
                continue
            for p in u["phones"]:
                if p["label"].endswith("1") and w["start"] <= p["start"] < w["end"]:
                    inside = rms[(times >= p["start"]) & (times < p["end"])]
                    candidates[who].append((p["start"], p["end"], float(inside.max()) if len(inside) else 0.))
    prominent = {}
    for who, vowels in candidates.items():
        level = sorted(v for *_, v in vowels)[int(len(vowels) * (1 - PROMINENT_SHARE))]
        prominent[who] = [(a, b) for a, b, v in vowels if v >= level]
    return {who: [tuple(x) for x in union(spans)] for who, spans in words.items()}, defaultdict(list, prominent)


def distance(t, spans):
    """Seconds from t to the nearest interval (0 inside one), or None without intervals."""
    return min((max(a - t, 0., t - b) for a, b in spans), default=None)


def chance_rate(words, stressed, step=0.01):
    """Share of own-speech time within BEAT_ALIGN_S of a stressed vowel."""
    grid = [a + k * step for a, b in words for k in range(int((b - a) / step))]
    near = [d is not None and d <= BEAT_ALIGN_S for d in (distance(t, stressed) for t in grid)]
    return round(sum(near) / len(near), 3) if near else None


def binomial_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def movements(frames):
    """Head movements of one track, with per-axis thresholds from its jitter."""
    noise = head_noise(frames)
    thresholds = {a: max(MIN_HEAD_DEG, NOISE_FACTOR * noise[a]) for a in AXES}
    found = []
    for run in runs(frames):
        if len(run) < 5:
            continue
        for group in merge_axes(classify([e for axis in AXES for e in excursions(run, axis, thresholds[axis])])):
            main = max(group, key=lambda c: abs(c["peak_deg"]) / thresholds[c["axis"]])
            yaw = [c for c in group if c["axis"] == "yaw"]
            found.append({
                "start": min(c["start"] for c in group), "end": max(c["end"] for c in group),
                "peak_t": main["peak_t"], "axis": main["axis"], "peak_deg": main["peak_deg"],
                "type": movement_type(group), "yaw_sign": math.copysign(1, max(yaw, key=lambda c: abs(c["peak_deg"]))
                                                                        ["peak_deg"]) if yaw else 0,
                "components": [{k: c[k] for k in ("axis", "type", "start", "end", "peak_deg")} for c in group]})
    return found, {a: round(v, 3) for a, v in noise.items()}, {a: round(v, 2) for a, v in thresholds.items()}


def gaze_link(m, shifts):
    """The gaze shift a movement belongs to, and whether their yaw directions agree."""
    best = None
    for s in shifts:
        if m["start"] < s["end_s"] + HEAD_FOLLOW_S and s["start_s"] - GAZE_LEAD_S < m["end"]:
            step = s["steps_deg"].get("gaze", s["steps_deg"].get("head"))
            agree = "n/a" if not step or not m["yaw_sign"] else "same" if step * m["yaw_sign"] > 0 else "opposite"
            if agree != "opposite" and (best is None or abs(s["start_s"] - m["start"]) < abs(best[0]["start_s"] - m["start"])):
                best = (s, agree)
    return best


def label(m, shifts, own_words, own_stressed):
    link = gaze_link(m, shifts)
    speaking = distance(m["peak_t"], own_words) == 0.
    near = distance(m["peak_t"], own_stressed) if speaking else None
    m.update(speaking=speaking, stress_distance_s=round(near, 3) if near is not None else None)
    if link:
        s, agree = link
        channel = "gaze" if "gaze" in s["steps_deg"] else "head" if "head" in s["steps_deg"] else "between_tracks"
        m.update(cls="gaze_driven", shift_id=s["shift_id"], shift_channel=channel, direction=agree,
                 gaze_from=s.get("from"), gaze_to=s.get("to"))
    elif speaking and m["end"] - m["start"] < BEAT_MAX_S and near is not None and near <= BEAT_ALIGN_S:
        m["cls"] = "speech_beat"
    elif any(k in m["type"].split("+") for k in SEMANTIC):
        m["cls"] = "gesture"
    else:
        m["cls"] = "other"
    return m


def words_in(alignment, a, b):
    return " ".join(f"{u['speaker'].upper()}: " * (i == 0) + w["label"]
                    for u in alignment["utterances"]
                    for i, w in enumerate([w for w in u["words"] if w["start"] < b and w["end"] > a]))


def evaluate(tracks, labels):
    """Gaze-driven movements against human MOVEs; head participation in human MOVEs."""
    human = defaultdict(list)
    for t in labels["tracks"]:
        if t["status"] == "annotated":
            human[t["shot_id"], t["character"]] += [s for s in t["segments"] if s["kind"] in ("MOVE", "HOLD")]

    def near_move(m, segs):
        return any(s["kind"] == "MOVE" and m["start"] < s["end_s"] + HEAD_FOLLOW_S
                   and s["start_s"] - GAZE_LEAD_S < m["end"] for s in segs)
    linked = [(t, m) for t in tracks for m in t["movements"] if m["cls"] == "gaze_driven"
              and (t["shot_id"], t["character"]) in human]
    on_move = sum(near_move(m, human[t["shot_id"], t["character"]]) for t, m in linked)
    moves = with_head = classified = 0
    for key, segs in human.items():
        ms = [m for t in tracks if (t["shot_id"], t["character"]) == key for m in t["movements"]]
        for s in segs:
            if s["kind"] != "MOVE":
                continue
            moves += 1
            hits = [m for m in ms if m["start"] < s["end_s"] + HEAD_FOLLOW_S and s["start_s"] - GAZE_LEAD_S < m["end"]]
            with_head += bool(hits)
            classified += any(m["cls"] == "gaze_driven" for m in hits)
    other_on_move = Counter(m["cls"] for t in tracks if (t["shot_id"], t["character"]) in human
                            for m in t["movements"] if m["cls"] != "gaze_driven"
                            and near_move(m, human[t["shot_id"], t["character"]]))
    return {"gaze_driven_movements": len(linked), "gaze_driven_on_human_move": on_move,
            "human_moves": moves, "human_moves_with_head_movement": with_head,
            "human_moves_whose_head_movement_is_gaze_driven": classified,
            "non_gaze_classes_on_human_moves": dict(other_on_move)}


def review_rows(tracks, alignment, seed=0):
    """All gestures and beats, plus a few random 'other' movements, for a human to classify."""
    pool = [(t, m) for t in tracks for m in t["movements"]]
    chosen = [(t, m) for t, m in pool if m["cls"] in ("gesture", "speech_beat")]
    rest = [(t, m) for t, m in pool if m["cls"] == "other"]
    chosen += random.Random(seed).sample(rest, min(REVIEW_OTHER, len(rest)))
    rows = []
    for t, m in sorted(chosen, key=lambda p: p[1]["start"]):
        rows.append({"head_id": m["head_id"], "shot_id": t["shot_id"], "character": t["character"],
                     "start_s": round(m["start"], 3), "end_s": round(m["end"], 3),
                     "play_start_s": round(m["start"] - PLAY_OFFSET_S, 2), "movement": m["type"],
                     "machine_class": m["cls"], "speaking": m["speaking"],
                     "words": words_in(alignment, m["start"] - 0.3, m["end"] + 0.3),
                     "human_class": "", "human_notes": ""})
    return rows


def readme(doc, evaluation):
    counts = Counter(m["cls"] for t in doc["tracks"] for m in t["movements"])
    lines = [f"# {doc['sequence_id']} · head-motion decomposition ({VERSION})", "",
             "Machine classes, not reviewed. Method: `docs/stage07_prototype.md`.", "",
             "| Track | Character | Pose | Frames | Movements | Gaze-driven | Beat | Gesture | Other |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t in doc["tracks"]:
        c = Counter(m["cls"] for m in t["movements"])
        lines.append(f"| {t['track_id']} | {t['character']} | {t['pose_source']} | {t['frames']} | "
                     f"{len(t['movements'])} | " + " | ".join(str(c.get(k, 0)) for k in CLASSES) + " |")
    lines.append(f"| all | | | | {sum(counts.values())} | " + " | ".join(str(counts.get(k, 0)) for k in CLASSES) + " |")
    b = doc["speech_beats"]
    lines += ["", "## Speech beats", "",
              (f"Short movements during own speech: {b['short_speaking']}; within {BEAT_ALIGN_S} s of a prominent "
               f"syllable: {b['aligned']} ({b['aligned_share']}). Chance (share of own-speech time that close): "
               f"{b['chance_rate']}; one-sided binomial p = {b['p_value']}.")]
    if evaluation:
        e = evaluation
        lines += ["", "## Gaze-driven against `labels_001`", "",
                  (f"- Gaze-driven movements on annotated tracks: {e['gaze_driven_movements']}; "
                   f"near a human MOVE: {e['gaze_driven_on_human_move']}."),
                  (f"- Human MOVEs: {e['human_moves']}; with a head movement nearby: "
                   f"{e['human_moves_with_head_movement']}; of those classed gaze-driven: "
                   f"{e['human_moves_whose_head_movement_is_gaze_driven']}."),
                  f"- Other classes near a human MOVE: {e['non_gaze_classes_on_human_moves']}."]
    lines += ["", "Review sheet: `review/head_motion_review.csv` (`human_class`: GAZE / BEAT / GESTURE / OTHER / NONE).",
              ""]
    return "\n".join(lines)


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    targets = read(args.targets / "gaze_targets.json")
    alignment = read(args.alignment)
    flame = flame_pose(args.flame / "flame_frames.parquet")
    direction = defaultdict(list)
    for r in pq.read_table(args.direction / "direction_frames.parquet",
                           columns=["track_id", "parquet_row", "movie_timestamp_sec", "head_yaw_deg",
                                    "head_pitch_deg"]).to_pylist():
        direction[r["track_id"]].append(r)
    audio = read(args.audio_prepare / "audio_prepare.json")
    times, rms = rms_envelope(args.audio_prepare / "sequence.wav", audio["start"])
    words, stressed = speech_spans(alignment, times, rms)
    words = defaultdict(list, words)
    tracks = []
    for looker in targets["lookers"]:
        who = looker["character"]
        for tid in looker["tracks"]:
            if tid in flame:
                pose, source = flame[tid], "flame"
            else:
                pose = openface_pose(direction[tid], args.full_sequence / looker["shot_id"] / tid /
                                     "eye_position_frames.parquet")
                source = "openface"
            frames = [{"t": t, "pitch": p, "yaw": y, "roll": r, "speech": "speaking" if distance(t, words[who]) == 0.
                       else "silent"} for t, p, y, r in sorted(pose)]
            if len(frames) < 5:
                continue
            found, noise, thresholds = movements(frames)
            shifts = looker["shifts"]
            for n, m in enumerate(found, 1):
                m["head_id"] = f"{tid}_hm{n:03d}"
                label(m, shifts, words[who], stressed[who])
            tracks.append({"track_id": tid, "shot_id": looker["shot_id"], "character": who, "pose_source": source,
                           "frames": len(frames), "noise_deg": noise, "threshold_deg": thresholds,
                           "movements": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
                                         for m in found]})
    short = [(t, m) for t in tracks for m in t["movements"]
             if m["speaking"] and m["end"] - m["start"] < BEAT_MAX_S and m["cls"] != "gaze_driven"]
    aligned = sum(m["cls"] == "speech_beat" for _, m in short)
    rates = {who: chance_rate(words[who], stressed[who]) for who in words if stressed[who]}
    weights = Counter(t["character"] for t, _ in short)
    chance = round(sum(rates.get(w, 0) * n for w, n in weights.items()) / len(short), 3) if short else None
    beats = {"short_speaking": len(short), "aligned": aligned,
             "aligned_share": round(aligned / len(short), 3) if short else None, "chance_rate": chance,
             "chance_rate_by_speaker": rates,
             "p_value": round(binomial_tail(aligned, len(short), chance), 4) if short and chance else None}
    doc = {"schema_version": VERSION, "movie_id": targets["movie_id"], "sequence_id": targets["sequence_id"],
           "human_verified": False,
           "parameters": {"gaze_lead_s": GAZE_LEAD_S, "head_follow_s": HEAD_FOLLOW_S, "beat_max_s": BEAT_MAX_S,
                          "beat_align_s": BEAT_ALIGN_S, "speech_margin_s": SPEECH_MARGIN_S,
                          "prominent_share": round(PROMINENT_SHARE, 3), "function_words": sorted(FUNCTION_WORDS),
                          "min_head_deg": MIN_HEAD_DEG, "noise_factor": NOISE_FACTOR,
                          "axes": "yaw + image right, pitch + down"},
           "sources": {name: {"file": str(p), "sha256": sha256_file(p)} for name, p in (
               ("targets", args.targets / "gaze_targets.json"), ("direction", args.direction / "direction_frames.parquet"),
               ("flame", args.flame / "flame_frames.parquet"), ("alignment", args.alignment),
               ("audio", args.audio_prepare / "sequence.wav"))},
           "speech_beats": beats, "tracks": tracks}
    evaluation = evaluate(tracks, read(args.labels)) if args.labels else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        (staged / "review").mkdir(parents=True)
        write_json(staged / "head_motion.json", {**doc, "evaluation": evaluation})
        rows = review_rows(tracks, alignment)
        with (staged / "review" / "head_motion_review.csv").open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["head_id"])
            writer.writeheader()
            writer.writerows(rows)
        (staged / "README.md").write_text(readme(doc, evaluation), encoding="utf-8")
        staged.rename(output)
    print(f"{len(tracks)} tracks, {sum(len(t['movements']) for t in tracks)} movements, {len(rows)} to review → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--targets", required=True, type=Path, help="Stage06.3 v2 targets run")
    parser.add_argument("--direction", required=True, type=Path, help="Stage06.2 v2 direction run")
    parser.add_argument("--flame", required=True, type=Path, help="Stage05 FLAME run")
    parser.add_argument("--full-sequence", required=True, type=Path, help="Stage06.2 full_sequence run (OpenFace roll)")
    parser.add_argument("--alignment", required=True, type=Path, help="Stage05 audio alignment.json")
    parser.add_argument("--audio-prepare", required=True, type=Path, help="Stage05 audio prepare run (sequence.wav)")
    parser.add_argument("--labels", type=Path, help="human gaze_labels.json, for evaluation (optional)")
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
