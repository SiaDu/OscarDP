"""Stage07 face events: brow, eyelid and mouth events from `face_regions`, with head events from `head_motion`.

Each channel is a per-frame face_regions measure. As for head movements, an event is a departure from a rolling
median (±BASELINE_S) in the channel's meaningful direction that peaks at max(floor, Z × noise) and is bounded where
it falls below half of that. Noise is the robust SD of the track's excursions in that speech state: frame-to-frame
jitter is far smaller than the FLAME fit's wobble at event time scales, so it is reported only as a diagnostic. Events
last at least MIN_S (eyelid closures MIN_BLINK_FRAMES frames); gaps up to MERGE_S are merged. Brow and mouth values are median-smoothed over 3 frames; the eyelid is
not, because blinks last only a few frames. Lower-face channels are split by the character's own speech: during
speech the residual after generic articulation is used, outside speech the raw measure; frames within
SPEECH_MARGIN_S of a word edge (mouth opening and closing) are skipped. Brows are reported on three channels: raw,
pitch-corrected and forehead wrinkles; each brow event lists the other channels that agree.

Events are machine evidence. `--marks` compares them with the reviewer's marks: present marks need an event of the
matching kind within TOLERANCE_S of the window; absent marks list events that should not be there; state marks
compare a held level or a rate with the rest of the track or the actor's other shots.
"""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.inputs import read

from .articulation import own_speech
from .face_head import FRAME_GAP_S, MERGE_S, SPEECH_MARGIN_S
from .head_motion import PLAY_OFFSET_S, distance

VERSION = "stage07.face_events.v1"
BASELINE_S = 1.0  # rolling-median half-width, as for head movements
Z = 3.
MIN_S = 0.2  # as for AU episodes
MIN_SPEAKING_S = 0.3  # mouth events during own speech, as for AU episodes
MIN_BLINK_FRAMES = 2
CLOSED_S = 0.5  # eyelid closures this long are eyes_closed, as LIDS in Stage06.2
MIN_NOISE_FRAMES = 24  # frames needed to estimate a track's noise in one speech state
MIN_WRINKLE_IOD_PX = 150  # smaller faces do not resolve forehead wrinkles
TOLERANCE_S = 0.25  # as for gaze shifts in Stage06.3
GAZE_PAD_S = 0.2
CHANNELS = {  # name: column, residual column during own speech, smoothed, floor, {sign: kind}
    "eyelid": ("eyelid", None, False, 0.05, {1: "lid_close", -1: "lid_raise"}),
    "brow_raw": ("brow_mm", None, True, 0.2, {1: "brow_raise", -1: "brow_lower"}),
    "brow_pitch_corrected": ("brow_pitch_corrected_mm", None, True, 0.2, {1: "brow_raise", -1: "brow_lower"}),
    "forehead_wrinkle": ("forehead_wrinkle", None, True, 0., {1: "brow_raise"}),
    "corner_lift": ("corner_lift_mm", "corner_lift_mm_residual", True, 0.2,
                    {1: "lip_corner_raise", -1: "lip_corner_depress"}),
    "upper_lip": ("upper_lip_mm", "upper_lip_mm_residual", True, 0.2, {-1: "upper_lip_raise"}),
    "lip_thickness": ("lip_thickness_mm", "lip_thickness_mm_residual", True, 0.2, {-1: "lip_press"}),
    "protrusion": ("protrusion_mm", "protrusion_mm_residual", True, 0.2, {1: "lip_protrude"}),
}
BROW = ("brow_raw", "brow_pitch_corrected", "forehead_wrinkle")
MATCH = {"blink": {"blink", "eyes_closed"}, "eyes_closed": {"eyes_closed", "blink"},
         "lid_close": {"blink", "eyes_closed"}}
HEAD_AXIS = {"head_nod": "pitch", "head_tilt": "roll", "head_shake": "yaw", "head_any": None}


def robust_sd(values):
    med = statistics.median(values)
    return 1.4826 * statistics.median(abs(v - med) for v in values)


def smooth3(values):
    return [statistics.median(values[max(0, i - 1):i + 2]) for i in range(len(values))]


def rolling_median(times, values, half=BASELINE_S):
    out, lo, hi = [], 0, 0
    for t in times:
        while times[lo] < t - half:
            lo += 1
        while hi < len(times) and times[hi] <= t + half:
            hi += 1
        out.append(statistics.median(values[lo:hi]))
    return out


def state_of(t, spans, mouth):
    if not mouth:
        return "any"
    d = distance(t, spans)
    if d == 0.:
        return "speaking"
    return "edge" if d is not None and d < SPEECH_MARGIN_S else "silent"


def runs(frames, key):
    """Consecutive frames with the same key and no missing frame between them."""
    out = []
    for f in frames:
        if out and f["t"] - out[-1][-1]["t"] <= FRAME_GAP_S and key(f) == key(out[-1][-1]):
            out[-1].append(f)
        else:
            out.append([f])
    return out


def channel_runs(frames, channel, spans):
    """Runs of frames in one speech state, each frame with its raw value and its excursion from the rolling median."""
    column, residual, smoothed, _, _ = CHANNELS[channel]
    mouth = residual is not None
    rows = []
    for f in frames:
        state = state_of(f["t"], spans, mouth)
        v = f[residual] if state == "speaking" else f[column]
        if state != "edge" and v is not None:
            rows.append({"t": f["t"], "state": state, "raw": v, "pitch": f["pitch"]})
    out = []
    for run in runs(rows, key=lambda r: r["state"]):
        times = [r["t"] for r in run]
        values = [r["raw"] for r in run]
        values = smooth3(values) if smoothed else values
        out.append([{**r, "excursion": v - b} for r, v, b in zip(run, values, rolling_median(times, values),
                                                                 strict=True)])
    return out


def noise_of(state_runs):
    """Per speech state: robust SD of the excursions (noise at the events' time scale; robust to sparse events) and,
    as a diagnostic, the frame-to-frame jitter (robust SD of raw differences / sqrt(2))."""
    excursion, diffs = defaultdict(list), defaultdict(list)
    for run in state_runs:
        excursion[run[0]["state"]] += [r["excursion"] for r in run]
        diffs[run[0]["state"]] += [b["raw"] - a["raw"] for a, b in pairwise(run)]
    return {s: {"excursion_sd": robust_sd(v), "jitter": robust_sd(diffs[s]) / math.sqrt(2) if len(diffs[s]) > 2
                else None} for s, v in excursion.items() if len(v) >= MIN_NOISE_FRAMES}


def spans_above(run, sign, threshold):
    """Departures that peak at >= threshold, bounded where they fall below half of it (as for head movements)."""
    dev = [sign * r["excursion"] for r in run]
    found, i = [], 0
    while i < len(dev):
        if dev[i] < threshold / 2:
            i += 1
            continue
        j = i
        while j + 1 < len(dev) and dev[j + 1] >= threshold / 2:
            j += 1
        peak = max(range(i, j + 1), key=lambda k: dev[k])
        if dev[peak] >= threshold:
            if found and run[i]["t"] - run[found[-1][1]]["t"] <= MERGE_S + FRAME_GAP_S:
                old = found.pop()
                peak = max((old[2], peak), key=lambda k: dev[k])
                i = old[0]
            found.append((i, j, peak))
        i = j + 1
    return found


def detect(frames, channel, spans, fps, traces):
    """Events of one channel on one track; returns (events, noise by state). Keeps the excursions in `traces`."""
    _, _, _, floor, kinds = CHANNELS[channel]
    state_runs = channel_runs(frames, channel, spans)
    noise = noise_of(state_runs)
    traces[frames[0]["track_id"], channel] = (state_runs, noise)
    events = []
    for run in state_runs:
        state = run[0]["state"]
        if state not in noise:
            continue
        sd = noise[state]["excursion_sd"]
        threshold = max(floor, Z * sd)
        for sign, kind in kinds.items():
            for i, j, peak in spans_above(run, sign, threshold):
                start, end = run[i]["t"], run[j]["t"] + 1 / fps
                if kind == "lid_close":
                    if j - i + 1 < MIN_BLINK_FRAMES:
                        continue
                    label = "eyes_closed" if end - start >= CLOSED_S else "blink"
                elif end - start < (MIN_SPEAKING_S if state == "speaking" else MIN_S):
                    continue
                else:
                    label = kind
                pitches = [r["pitch"] for r in run[i:j + 1]]
                events.append({"channel": channel, "kind": label, "start_s": round(start, 3),
                               "end_s": round(end, 3), "peak_t": round(run[peak]["t"], 3),
                               "peak_excursion": round(run[peak]["excursion"], 4),
                               "peak_z": round(run[peak]["excursion"] / sd, 1) if sd else None,
                               "state": state, "pitch_change_deg": round(max(pitches) - min(pitches), 1)})
    return events, {s: {k: v and round(v, 4) for k, v in n.items()} for s, n in noise.items()}


def overlaps(a, b, pad=0.):
    return a["start_s"] - pad < b["end_s"] and b["start_s"] < a["end_s"] + pad


def head_events(head_motion):
    out = []
    for track in head_motion["tracks"]:
        for m in track["movements"]:
            out.append({"event_id": m["head_id"], "track_id": track["track_id"], "shot_id": track["shot_id"],
                        "character": track["character"], "channel": f"head_{track['pose_source']}",
                        "kind": m["type"], "head_class": m["cls"], "start_s": m["start"], "end_s": m["end"],
                        "peak_t": m["peak_t"], "axes": sorted({c["axis"] for c in m["components"]}),
                        "speaking": m["speaking"]})
    return out


def load_frames(path):
    cols = ["track_id", "shot_id", "character", "movie_timestamp_sec", "head_pitch_deg", "own_speech",
            *{c for spec in CHANNELS.values() for c in spec[:2] if c}]
    tracks = defaultdict(list)
    for r in pq.read_table(path, columns=cols).to_pylist():
        tracks[r["track_id"]].append({**r, "t": r["movie_timestamp_sec"], "pitch": r["head_pitch_deg"]})
    return {k: sorted(v, key=lambda f: f["t"]) for k, v in tracks.items()}


def face_events(frames_by_track, regions, speech, shifts, heads, skip_wrinkle, traces):
    events, noise = [], {}
    for tid, frames in frames_by_track.items():
        who, shot = frames[0]["character"], frames[0]["shot_id"]
        spans = speech.get(who.upper(), [])
        info = regions["tracks"][tid]["forehead_wrinkle"]
        fps = (len(frames) - 1) / (frames[-1]["t"] - frames[0]["t"])
        found = []
        for channel in CHANNELS:
            if channel == "forehead_wrinkle" and (tid in skip_wrinkle or info.get("iod_px", 0) < MIN_WRINKLE_IOD_PX):
                continue
            new, noise[tid, channel] = detect(frames, channel, spans, fps, traces)
            found += new
        found.sort(key=lambda e: (e["start_s"], e["channel"]))
        for n, e in enumerate(found, 1):
            e.update(event_id=f"{tid}_fe{n:03d}", track_id=tid, shot_id=shot, character=who,
                     speaking=any(a < e["end_s"] and e["start_s"] < b for a, b in spans),
                     gaze_shifts=[s["shift_id"] for s in shifts.get(tid, [])
                                  if overlaps(e, {"start_s": s["start_s"], "end_s": s["end_s"]}, GAZE_PAD_S)],
                     head_movements=[h["event_id"] for h in heads if h["track_id"] == tid and overlaps(e, h)])
        for e in found:
            if e["channel"] in BROW:
                e["brow_agreement"] = sorted({o["channel"] for o in found if o["channel"] in BROW
                                              and o["channel"] != e["channel"] and o["kind"] == e["kind"]
                                              and overlaps(e, o)})
        events += found
    return events, {f"{t}|{c}": v for (t, c), v in noise.items()}


# ---------- marks ----------

def matches(event, mark):
    kind = mark["kind"]
    if kind in HEAD_AXIS:
        axis = HEAD_AXIS[kind]
        return "axes" in event and (axis is None or axis in event["axes"])
    return event["kind"] in MATCH.get(kind, {kind})


def in_window(event, window, pad=TOLERANCE_S):
    return overlaps(event, {"start_s": window[0], "end_s": window[1]}, pad)


def brief(e):
    keys = ("event_id", "channel", "kind", "start_s", "end_s", "peak_z", "head_class")
    return {k: e[k] for k in keys if k in e}


def closest(traces, mark):
    """Largest excursion in the window, in noise units, on each channel that can produce the mark's kind."""
    wanted = MATCH.get(mark["kind"], {mark["kind"]})
    a, b = mark["window"]
    out = {}
    for (tid, channel), (state_runs, noise) in traces.items():
        signs = [sign for sign, kind in CHANNELS[channel][4].items()
                 if kind in wanted or (kind == "lid_close" and wanted & {"blink", "eyes_closed"})]
        if tid != mark["track_id"] or not signs:
            continue
        z = [signs[0] * r["excursion"] / noise[r["state"]]["excursion_sd"] for run in state_runs for r in run
             if a - TOLERANCE_S <= r["t"] <= b + TOLERANCE_S and r["state"] in noise
             and noise[r["state"]]["excursion_sd"]]
        out[channel] = round(max(z), 1) if z else None
    return out


def lip_state(frames_by_track, track_id, column="lip_thickness_mm"):
    """Silent-frame median of a measure on this track against the same actor's other tracks."""
    who = frames_by_track[track_id][0]["character"]
    medians = {}
    for tid, frames in frames_by_track.items():
        values = [f[column] for f in frames if not f["own_speech"] and f[column] is not None]
        if frames[0]["character"] == who and len(values) >= MIN_NOISE_FRAMES:
            medians[tid] = statistics.median(values)
    others = [v for t, v in medians.items() if t != track_id]
    if track_id not in medians or not others:
        return {"status": "not enough silent frames"}
    return {"measure": column, "track_median_mm": round(medians[track_id], 2),
            "other_tracks_mm": {t: round(v, 2) for t, v in sorted(medians.items()) if t != track_id},
            "difference_to_others_median_mm": round(medians[track_id] - statistics.median(others), 2),
            "rank_from_thinnest": sorted(medians.values()).index(medians[track_id]) + 1, "tracks": len(medians),
            "supported": medians[track_id] < min(others)}


def rate_state(events, frames, mark):
    """Eyelid closures per second inside the window against the rest of the track."""
    a, b = mark["window"]
    times = [f["t"] for f in frames]
    inside_s = max(0., min(b, times[-1]) - max(a, times[0]))
    outside_s = times[-1] - times[0] - inside_s
    closes = [e for e in events if e["track_id"] == mark["track_id"] and matches(e, mark)]
    n_in = sum(a <= e["peak_t"] <= b for e in closes)
    n_out = len(closes) - n_in
    rate_in = n_in / inside_s if inside_s else None
    rate_out = n_out / outside_s if outside_s > 1 else None
    return {"events_in_window": n_in, "window_s": round(inside_s, 2), "rate_in_per_s": rate_in and round(rate_in, 2),
            "events_outside": n_out, "outside_s": round(outside_s, 2),
            "rate_outside_per_s": rate_out and round(rate_out, 2),
            "supported": rate_in is not None and rate_out is not None and rate_in > rate_out,
            "events": [brief(e) for e in closes if a <= e["peak_t"] <= b]}


def evaluate(marks, events, frames_by_track, traces):
    results = []
    for mark in marks["marks"]:
        own = [e for e in events if e["track_id"] == mark["track_id"]]
        nearby = [e for e in own if in_window(e, mark["window"])]
        r = {k: mark[k] for k in ("mark_id", "track_id", "kind", "kinds", "expect", "scope", "window") if k in mark}
        if mark["scope"] == "state":
            r["state"] = (lip_state(frames_by_track, mark["track_id"]) if mark["kind"] == "lip_press"
                          else rate_state(own, frames_by_track[mark["track_id"]], mark))
            r["found"] = r["state"].get("supported", False)
        elif mark["expect"] == "absent":
            wrong = [e for e in own if e["kind"] in mark["kinds"] and in_window(e, mark["window"], 0.)]
            r["unexpected"] = [brief(e) for e in wrong]
            r["found"] = bool(wrong)
        else:
            hits = [e for e in nearby if matches(e, mark)]
            r["hits"] = [brief(e) for e in hits]
            r["found"] = bool(hits)
            if mark["kind"] == "brow_raise":
                r["by_brow_channel"] = {c: any(e["channel"] == c for e in hits) for c in BROW}
            if mark["kind"] not in HEAD_AXIS:
                r["peak_z_in_window"] = closest(traces, mark)
        r["other_events_nearby"] = [brief(e) for e in nearby if brief(e) not in r.get("hits", [])]
        results.append(r)
    present = [r for r in results if r["expect"] == "present"]
    return {"marks": results,
            "present_found": f"{sum(r['found'] for r in present)}/{len(present)}",
            "absent_clean": f"{sum(not r['found'] for r in results if r['expect'] == 'absent')}/"
                            f"{sum(r['expect'] == 'absent' for r in results)}",
            "tolerance_s": TOLERANCE_S}


# ---------- outputs ----------

def summary(events, frames_by_track):
    minutes = sum(f[-1]["t"] - f[0]["t"] for f in frames_by_track.values()) / 60
    face = [e for e in events if "axes" not in e]
    by = Counter((e["channel"], e["kind"]) for e in face)
    brow = Counter(tuple(sorted([e["channel"], *e["brow_agreement"]])) for e in face if e["channel"] in BROW)
    return {"track_minutes": round(minutes, 2), "face_events": len(face),
            "per_channel_kind": {f"{c}|{k}": {"events": n, "per_minute": round(n / minutes, 1)}
                                 for (c, k), n in sorted(by.items())},
            "brow_channel_combinations": {"+".join(k): v for k, v in sorted(brow.items())},
            "brow_events_with_pitch_change_over_3deg": {
                c: f"{sum(e['pitch_change_deg'] > 3 for e in face if e['channel'] == c)}/"
                   f"{sum(e['channel'] == c for e in face)}" for c in BROW}}


def review_groups(events):
    """Face events for review; overlapping brow events of one kind on one track become one row."""
    face = sorted((e for e in events if "axes" not in e), key=lambda e: (e["track_id"], e["start_s"]))
    groups = []
    for e in face:
        g = next((g for g in groups if e["channel"] in BROW and g[0]["channel"] in BROW
                  and g[0]["track_id"] == e["track_id"] and g[0]["kind"] == e["kind"]
                  and any(overlaps(e, o) for o in g)), None)
        if g:
            g.append(e)
        else:
            groups.append([e])
    return groups


def review_rows(events):
    rows = []
    for g in sorted(review_groups(events), key=lambda g: (min(e["start_s"] for e in g), g[0]["track_id"])):
        e, start = g[0], min(x["start_s"] for x in g)
        rows.append({"event_ids": " ".join(x["event_id"] for x in g), "shot_id": e["shot_id"],
                     "character": e["character"], "channels": "+".join(sorted({x["channel"] for x in g})),
                     "kind": e["kind"], "start_s": start, "end_s": max(x["end_s"] for x in g),
                     "play_start_s": round(start - PLAY_OFFSET_S, 2),
                     "peak_z": max((x["peak_z"] for x in g if x["peak_z"] is not None), key=abs, default=None),
                     "speaking": any(x["speaking"] for x in g), "at_gaze_shift": any(x["gaze_shifts"] for x in g),
                     "pitch_change_deg": max(x["pitch_change_deg"] for x in g),
                     "human_visible": "", "human_kind": "", "human_notes": ""})
    return rows


def readme(doc):
    s, ev = doc["summary"], doc.get("evaluation")
    lines = [f"# {doc['sequence_id']} · face events ({VERSION})", "",
             "Machine evidence, not reviewed. Method: `docs/stage07_prototype.md`.", "",
             (f"{s['face_events']} face events over {s['track_minutes']} track-minutes, plus "
              f"{doc['head_event_count']} head movements from head_motion."), "",
             "| Channel | Kind | Events | Per minute |", "| --- | --- | --- | --- |"]
    for key, v in s["per_channel_kind"].items():
        c, k = key.split("|")
        lines.append(f"| {c} | {k} | {v['events']} | {v['per_minute']} |")
    lines += ["", "Brow channel combinations (an event and the other channels that agree):", ""]
    lines += [f"- {k}: {v}" for k, v in s["brow_channel_combinations"].items()]
    if ev:
        lines += ["", f"## Reviewer marks (tolerance ±{ev['tolerance_s']} s)", "",
                  f"Present marks found: {ev['present_found']}. Absent marks clean: {ev['absent_clean']}.", "",
                  "| Mark | Track | Kind | Expect | Result | Matching events |", "| --- | --- | --- | --- | --- | --- |"]
        for r in ev["marks"]:
            kind = r.get("kind") or "/".join(r["kinds"])
            if r["scope"] == "state":
                st = r["state"]
                detail = (f"{st.get('track_median_mm')} mm vs others {st.get('other_tracks_mm')}"
                          if "track_median_mm" in st else
                          f"{st.get('rate_in_per_s')}/s in window vs {st.get('rate_outside_per_s')}/s outside")
            elif r["expect"] == "absent":
                detail = ", ".join(f"{e['kind']} {e['start_s']}" for e in r["unexpected"]) or "none"
            else:
                near = ", ".join(f"{c} {z}" for c, z in r.get("peak_z_in_window", {}).items())
                detail = ", ".join(f"{e['channel']} {e['kind']} {e['start_s']}–{e['end_s']}" for e in r["hits"]) or (
                    f"closest z: {near}" if near else "—")
            verdict = ("unexpected event" if r["found"] else "clean") if r["expect"] == "absent" else \
                ("found" if r["found"] else "missed")
            lines.append(f"| {r['mark_id']} | {r['track_id'][5:11]} | {kind} | {r['expect']} | {verdict} | {detail} |")
    lines += ["", (f"`review/face_events_review.csv`: {doc['review_rows']} rows, every face event (overlapping brow "
                   "events of one kind merged), with empty `human_visible` (YES / NO / UNSURE), `human_kind` and "
                   "`human_notes`."), ""]
    return "\n".join(lines)


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    regions = read(args.regions / "regions.json")
    frames_by_track = load_frames(args.regions / "regions_frames.parquet")
    speech = own_speech(read(args.alignment))
    shifts, heads = {}, []
    if args.targets:
        targets = read(args.targets / "gaze_targets.json")
        shifts = {tid: looker["shifts"] for looker in targets["lookers"] for tid in looker["tracks"]}
    if args.head_motion:
        heads = head_events(read(args.head_motion / "head_motion.json"))
    traces = {}
    events, noise = face_events(frames_by_track, regions, speech, shifts, heads, set(args.skip_wrinkle), traces)
    events += heads
    doc = {"schema_version": VERSION, "movie_id": regions["movie_id"], "sequence_id": regions["sequence_id"],
           "human_verified": False,
           "parameters": {"baseline_s": BASELINE_S, "z": Z, "min_s": MIN_S, "min_speaking_s": MIN_SPEAKING_S,
                          "min_blink_frames": MIN_BLINK_FRAMES, "closed_s": CLOSED_S, "merge_s": MERGE_S,
                          "speech_margin_s": SPEECH_MARGIN_S, "min_noise_frames": MIN_NOISE_FRAMES,
                          "min_wrinkle_iod_px": MIN_WRINKLE_IOD_PX, "gaze_pad_s": GAZE_PAD_S,
                          "channels": {c: {"column": v[0], "speech_residual": v[1], "smoothed": v[2], "floor": v[3],
                                           "kinds": {str(k): n for k, n in v[4].items()}}
                                       for c, v in CHANNELS.items()},
                          "skip_wrinkle": {t: args.skip_wrinkle_reason for t in args.skip_wrinkle}},
           "noise": noise, "head_event_count": len(heads), "summary": summary(events, frames_by_track),
           "events": events}
    sources = [("regions", args.regions / "regions_frames.parquet"), ("alignment", args.alignment)]
    sources += [("targets", args.targets / "gaze_targets.json")] if args.targets else []
    sources += [("head_motion", args.head_motion / "head_motion.json")] if args.head_motion else []
    doc["inputs_missing"] = [n for n, a in (("gaze shifts", args.targets), ("head movements", args.head_motion)) if not a]
    if args.marks:
        doc["evaluation"] = evaluate(read(args.marks), events, frames_by_track, traces)
        sources.append(("marks", args.marks))
    doc["sources"] = {k: {"file": str(p), "sha256": sha256_file(p)} for k, p in sources}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        (staged / "review").mkdir(parents=True)
        rows = review_rows(events)
        doc["review_rows"] = len(rows)
        write_json(staged / "face_events.json", doc)
        with (staged / "review" / "face_events_review.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (staged / "README.md").write_text(readme(doc), encoding="utf-8")
        staged.rename(output)
    print(json.dumps({"face_events": doc["summary"]["face_events"],
                      **({k: doc["evaluation"][k] for k in ("present_found", "absent_clean")} if args.marks else {})}))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--regions", required=True, type=Path, help="face_regions run")
    parser.add_argument("--head-motion", type=Path, help="head_motion run; without it no head events")
    parser.add_argument("--targets", type=Path, help="Stage06.3 v2 targets run (gaze shifts); without it no gaze flags")
    parser.add_argument("--alignment", required=True, type=Path, help="Stage05 audio alignment.json")
    parser.add_argument("--marks", type=Path, help="reviewer marks JSON, for evaluation only")
    parser.add_argument("--skip-wrinkle", nargs="*", default=[], help="tracks whose forehead patch failed QC")
    parser.add_argument("--skip-wrinkle-reason", default="", help="why, recorded in the output")
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
