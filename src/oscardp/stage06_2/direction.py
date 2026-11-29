"""Stage06.2 v2 · per-Track gaze direction from iris position and head pose, cut into HOLD / SHIFT / LIDS.

Gaze yaw = K · (iris x − 0.5) + A · head yaw, in degrees. Iris x is the iris centre between the two eye corners in
the image (0 = image-left corner, 1 = image-right corner). The iris lies about 1 cm in front of the corners, so it
moves against them when the whole head turns as well as when the eye turns: to first order it follows gaze relative
to the camera. K = eye width / iris-plane radius (30 mm / 11 mm, as degrees); A = corner-midpoint depth in front
of the eyeball centre / radius (3 mm / 11 mm) adds the part of a head turn the corners cancel. Only differences
within one camera setup are meaningful. Head yaw and pitch are OpenFace head directions in camera axes (x right,
y down): positive yaw is toward image right, positive pitch is downward.
"""

import argparse
import math
import statistics
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from oscardp.shots.transnet import sha256_file

from .evidence_replay import write_json
from .inputs import read

VERSION = "stage06.2.direction.v2"
K_DEG = math.degrees(30 / 11)  # ≈156° of gaze per eye width of iris movement
A_HEAD = 3 / 11  # share of head yaw not seen in iris x
SIDES = ("left", "right")
SMOOTH = 3  # running median over this many samples
WINDOW_S = 0.25  # plateau window on each side of a step
MIN_SAMPLES = 3  # per window, and per HOLD for a channel to count
STEP_DEG = 10.0  # median step between the two windows
MAX_GAP_S = 0.5  # never compare across, or hold through, a longer stretch without measurement
BAND = 0.25  # a shift lasts while the signal is further than this share of the step from its plateau
MERGE_S = 0.12  # shifts of different channels closer than this are one shift
LIDS_S = 0.5  # eyes closed at least this long: lowered or closed eyes (LIDS); shorter: a blink
MIN_PAIR_FRAMES = 10  # frames with both irises needed to correct a one-eye frame
EYE_COLUMNS = ["movie_timestamp_sec", "source_next_timestamp_sec", "global_frame_index", "parquet_row",
               "left_eye_x", "right_eye_x"]
FRAME_COLUMNS = {
    "shot_id": pa.string(), "track_id": pa.string(), "global_frame_index": pa.int64(), "parquet_row": pa.int64(),
    "movie_timestamp_sec": pa.float64(), "source_next_timestamp_sec": pa.float64(), "eyes_used": pa.string(),
    "iris_x": pa.float64(), "gaze_yaw_deg": pa.float64(), "head_yaw_deg": pa.float64(),
    "head_pitch_deg": pa.float64(), "lids": pa.string(), "aperture": pa.float64(), "label": pa.string(),
    "segment_id": pa.string(),
}


def head_angles(direction):
    """OpenFace head forward vector (camera axes, +z away from the camera) → yaw, pitch in degrees."""
    x, y, z = direction
    return math.degrees(math.atan2(x, -z)), math.degrees(math.atan2(y, math.hypot(x, z)))


def iris_offset(frames):
    """Median left − right iris x over frames where both eyes are usable, or None if too few."""
    d = [f["eyes"]["left"] - f["eyes"]["right"] for f in frames if len(f["eyes"]) == 2]
    return statistics.median(d) if len(d) >= MIN_PAIR_FRAMES else None


def iris_x(eyes, offset):
    """Two-eye mean; one eye shifted by half the Track's left−right offset so the series has no step."""
    if len(eyes) == 2:
        return (eyes["left"] + eyes["right"]) / 2
    if len(eyes) != 1 or offset is None:
        return None
    side, x = next(iter(eyes.items()))
    return x - offset / 2 if side == "left" else x + offset / 2


def load_frames(eye_path, observations):
    """Join Stage06.2 eye positions with the latest eye-observability QC, row by row."""
    by_row = {o["parquet_row"]: o for o in observations}
    rows = pq.read_table(eye_path, columns=EYE_COLUMNS).to_pylist()
    if len(rows) != len(by_row) or any(r["parquet_row"] not in by_row for r in rows):
        raise ValueError(f"Eye positions and QC cover different frames: {eye_path}")
    frames = []
    for r in sorted(rows, key=lambda r: r["movie_timestamp_sec"]):
        o = by_row[r["parquet_row"]]
        if o["global_frame_index"] != r["global_frame_index"] or o["movie_timestamp_sec"] != r["movie_timestamp_sec"]:
            raise ValueError(f"Frame clock differs from QC at row {r['parquet_row']}: {eye_path}")
        seen = o["eye_observability"]
        states = [seen[s]["state"] for s in SIDES]
        eyes = {s: r[f"{s}_eye_x"] for s in SIDES if seen[s]["state"] == "eye_open"
                and o["eye_position_status"][s]["usable"] and r[f"{s}_eye_x"] is not None}
        apertures = [seen[s]["aperture"] for s in SIDES if seen[s].get("aperture") is not None]
        head = head_angles(o["head_facing_direction"]) if o["head_pose_status"]["usable"] else (None, None)
        frames.append({
            "global_frame_index": r["global_frame_index"], "parquet_row": r["parquet_row"],
            "t": r["movie_timestamp_sec"], "next_t": r["source_next_timestamp_sec"], "eyes": eyes,
            "head_yaw": head[0], "head_pitch": head[1], "aperture": statistics.mean(apertures) if apertures else None,
            "lids": "open" if "eye_open" in states else "closed" if "eye_closed" in states else "unknown",
        })
    return frames


def add_gaze(frames):
    offset = iris_offset(frames)
    for f in frames:
        x = iris_x(f["eyes"], offset)
        f["iris_x"] = x
        f["eyes_used"] = "both" if len(f["eyes"]) == 2 else next(iter(f["eyes"])) if x is not None else "none"
        f["gaze_yaw"] = K_DEG * (x - 0.5) + A_HEAD * f["head_yaw"] if x is not None and f["head_yaw"] is not None \
            else None
    return offset


def series(frames, key):
    """(frame index, value) of valid samples, running-median smoothed without crossing a long gap."""
    samples = [(i, f[key]) for i, f in enumerate(frames) if f[key] is not None]
    out, half = [], SMOOTH // 2
    for n, (i, _) in enumerate(samples):
        near = [v for j, v in samples[max(0, n - half):n + half + 1]
                if abs(frames[j]["t"] - frames[i]["t"]) <= MAX_GAP_S]
        out.append((i, statistics.median(near)))
    return out


def steps(frames, samples, threshold=STEP_DEG):
    """Steps of at least `threshold` between the medians of the WINDOW_S before and after a sample boundary.

    Returns shifts as (first moving frame, landing frame, step): frames first..landing−1 are in motion; equal
    indices mean the step falls between two frames.
    """
    n = len(samples)
    idx = [i for i, _ in samples]
    t = np.array([frames[i]["t"] for i in idx])
    end = np.array([frames[i]["next_t"] for i in idx])
    v = np.array([x for _, x in samples])
    candidates = []
    for k in range(1, n):
        if t[k] - end[k - 1] > MAX_GAP_S:
            continue
        before = v[max(0, k - 64):k][t[max(0, k - 64):k] > end[k - 1] - WINDOW_S]
        after = v[k:k + 64][t[k:k + 64] < t[k] + WINDOW_S]
        if len(before) >= MIN_SAMPLES and len(after) >= MIN_SAMPLES:
            a, b = float(np.median(before)), float(np.median(after))
            if abs(b - a) >= threshold:
                candidates.append((k, a, b))
    kept = []
    for k, a, b in sorted(candidates, key=lambda c: -abs(c[2] - c[1])):
        if all(abs(t[k] - t[j]) >= WINDOW_S for j, _, _ in kept):
            kept.append((k, a, b))
    shifts = []
    for k, a, b in sorted(kept):
        band = BAND * abs(b - a)
        last = k - 1
        while last > 0 and abs(v[last] - a) > band and t[last - 1] > end[k - 1] - WINDOW_S:
            last -= 1
        land = k
        while land < n - 1 and abs(v[land] - b) > band and t[land + 1] < t[k] + WINDOW_S:
            land += 1
        shifts.append((idx[last] + 1, idx[land], b - a))
    return shifts


def covered(frames, samples, i):
    """True when a channel has MIN_SAMPLES on both sides of frame i within WINDOW_S."""
    t = frames[i]["t"]
    before = sum(1 for j, _ in samples if j < i and t - WINDOW_S < frames[j]["t"])
    after = sum(1 for j, _ in samples if j >= i and frames[j]["t"] < t + WINDOW_S)
    return before >= MIN_SAMPLES and after >= MIN_SAMPLES


def find_shifts(frames):
    """Gaze and pitch steps everywhere; head-yaw steps only where gaze is not measured on both sides."""
    gaze, head, pitch = (series(frames, k) for k in ("gaze_yaw", "head_yaw", "head_pitch"))
    found = [(a, b, s, "gaze") for a, b, s in steps(frames, gaze)]
    found += [(a, b, s, "pitch") for a, b, s in steps(frames, pitch)]
    found += [(a, b, s, "head") for a, b, s in steps(frames, head) if not covered(frames, gaze, b)]
    merged = []
    for a, b, s, channel in sorted(found):
        if merged and frames[a]["t"] <= frames[merged[-1]["landing"]]["t"] + MERGE_S:
            m = merged[-1]
            m["first"], m["landing"] = min(m["first"], a), max(m["landing"], b)
            m["steps"][channel] = round(s, 2)
            continue
        merged.append({"first": a, "landing": b, "steps": {channel: round(s, 2)}})
    return merged


def closed_runs(frames):
    """Runs of frames whose observable eyes are closed: (first, last, duration)."""
    runs, start = [], None
    for i, f in enumerate([*frames, {"lids": "end"}]):
        if f["lids"] == "closed" and start is None:
            start = i
        elif f["lids"] != "closed" and start is not None:
            runs.append((start, i - 1, frames[i - 1]["next_t"] - frames[start]["t"]))
            start = None
    return runs


def median_iqr(values):
    if not values:
        return None, None
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    return round(float(q2), 2), round(float(q3 - q1), 2)


def segment(frames, track_id):
    """Label every frame HOLD / SHIFT / LIDS / GAP and return segments, shifts and blinks."""
    shifts = find_shifts(frames)
    label = ["HOLD"] * len(frames)
    boundary = set()
    for s in shifts:
        for i in range(s["first"], s["landing"]):
            label[i] = "SHIFT"
        boundary.add(s["landing"])
    blinks = []
    for a, b, duration in closed_runs(frames):
        if duration >= LIDS_S:
            label[a:b + 1] = ["LIDS"] * (b - a + 1)
        else:
            blinks.append({"start_s": frames[a]["t"], "end_s": frames[b]["next_t"]})
    unmeasured = [f["gaze_yaw"] is None and f["head_yaw"] is None for f in frames]
    i = 0
    while i < len(frames):
        j = i
        while j < len(frames) and unmeasured[j] and label[j] == "HOLD":
            j += 1
        if j > i and frames[j - 1]["next_t"] - frames[i]["t"] > MAX_GAP_S:
            label[i:j] = ["GAP"] * (j - i)
        i = max(j, i + 1)
    segments, start = [], 0
    for i in range(1, len(frames) + 1):
        if i < len(frames) and label[i] == label[start] and not (i in boundary and label[i] == "HOLD") \
                and frames[i]["t"] - frames[i - 1]["next_t"] <= MAX_GAP_S:
            continue
        part = frames[start:i]
        gaze = [f["gaze_yaw"] for f in part if f["gaze_yaw"] is not None]
        head = [f["head_yaw"] for f in part if f["head_yaw"] is not None]
        pitch = [f["head_pitch"] for f in part if f["head_pitch"] is not None]
        seg = {"segment_id": f"{track_id}_d{len(segments) + 1:03d}", "kind": label[start],
               "start_s": part[0]["t"], "end_s": part[-1]["next_t"], "frames": len(part),
               "gaze_frames": len(gaze), "head_frames": len(head)}
        if seg["kind"] in ("HOLD", "LIDS"):
            seg["gaze_yaw_deg"], seg["gaze_yaw_iqr"] = median_iqr(gaze) if len(gaze) >= MIN_SAMPLES else (None, None)
            seg["head_yaw_deg"], seg["head_yaw_iqr"] = median_iqr(head) if len(head) >= MIN_SAMPLES else (None, None)
            seg["head_pitch_deg"], _ = median_iqr(pitch) if len(pitch) >= MIN_SAMPLES else (None, None)
        for f in part:
            f["label"], f["segment_id"] = seg["kind"], seg["segment_id"]
        segments.append(seg)
        start = i
    shift_records = [{"shift_id": f"{track_id}_s{n:03d}", "start_s": frames[s["first"]]["t"],
                      "end_s": frames[s["landing"]]["t"], "steps_deg": s["steps"]} for n, s in enumerate(shifts, 1)]
    return segments, shift_records, blinks


def track_record(shot_id, track_id, frames, offset, segments, shifts, blinks):
    kinds = Counter(s["kind"] for s in segments)
    return {"shot_id": shot_id, "track_id": track_id, "frames": len(frames),
            "gaze_frames": sum(f["gaze_yaw"] is not None for f in frames),
            "head_frames": sum(f["head_yaw"] is not None for f in frames),
            "iris_left_minus_right": round(offset, 4) if offset is not None else None,
            "segment_counts": dict(sorted(kinds.items())), "segments": segments, "shifts": shifts, "blinks": blinks}


def frame_rows(shot_id, track_id, frames):
    return [{"shot_id": shot_id, "track_id": track_id, "global_frame_index": f["global_frame_index"],
             "parquet_row": f["parquet_row"], "movie_timestamp_sec": f["t"], "source_next_timestamp_sec": f["next_t"],
             "eyes_used": f["eyes_used"], "iris_x": f["iris_x"], "gaze_yaw_deg": f["gaze_yaw"],
             "head_yaw_deg": f["head_yaw"], "head_pitch_deg": f["head_pitch"], "lids": f["lids"],
             "aperture": f["aperture"], "label": f["label"], "segment_id": f["segment_id"]} for f in frames]


def readme(doc):
    lines = [f"# {doc['sequence_id']} · Stage06.2 gaze direction ({VERSION})", "",
             "Machine segmentation, not reviewed. Method: `docs/stage06_2_gaze_direction.md`.", "",
             "| Track | Frames | Gaze (iris) | Head | HOLD | SHIFT | LIDS | GAP | Blinks |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t in doc["tracks"]:
        c = t["segment_counts"]
        lines.append(f"| {t['track_id']} | {t['frames']} | {t['gaze_frames'] / t['frames']:.0%} | "
                     f"{t['head_frames'] / t['frames']:.0%} | {c.get('HOLD', 0)} | {len(t['shifts'])} | "
                     f"{c.get('LIDS', 0)} | {c.get('GAP', 0)} | {len(t['blinks'])} |")
    return "\n".join([*lines, ""])


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    timeline_path = args.full_sequence / "sequence_gaze_timeline.json"
    qc_path = args.eye_qc / "eye_observability_frames.parquet"
    timeline = read(timeline_path)
    by_track = {}
    for o in pq.read_table(qc_path).to_pylist():
        by_track.setdefault((o["shot_id"], o["track_id"]), []).append(o)
    tracks, rows = [], []
    for (shot_id, track_id), observations in sorted(by_track.items()):
        eye_path = args.full_sequence / shot_id / track_id / "eye_position_frames.parquet"
        frames = load_frames(eye_path, observations)
        offset = add_gaze(frames)
        segments, shifts, blinks = segment(frames, track_id)
        tracks.append(track_record(shot_id, track_id, frames, offset, segments, shifts, blinks))
        rows += frame_rows(shot_id, track_id, frames)
    doc = {
        "schema_version": VERSION, "movie_id": timeline["movie_id"], "sequence_id": timeline["sequence_id"],
        "human_verified": False,
        "time_basis": "movie seconds; segments start-inclusive, end-exclusive (source next PTS of the last frame)",
        "method": {"gaze_yaw": "K·(iris_x − 0.5) + A·head_yaw", "K_deg_per_eye_width": round(K_DEG, 2),
                   "A_head": round(A_HEAD, 3), "smooth_samples": SMOOTH, "window_s": WINDOW_S,
                   "min_samples": MIN_SAMPLES, "step_deg": STEP_DEG, "max_gap_s": MAX_GAP_S, "band": BAND,
                   "merge_s": MERGE_S, "lids_s": LIDS_S, "axes": "yaw + = image right, pitch + = down",
                   "head_steps": "only where gaze lacks samples on either side"},
        "sources": {"timeline": {"file": str(timeline_path), "sha256": sha256_file(timeline_path)},
                    "eye_qc": {"file": str(qc_path), "sha256": sha256_file(qc_path)}},
        "tracks": tracks,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        schema = pa.schema(list(FRAME_COLUMNS.items()))
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), staged / "direction_frames.parquet")
        write_json(staged / "direction_segments.json", doc)
        (staged / "README.md").write_text(readme(doc), encoding="utf-8")
        staged.rename(output)
    print(f"{len(tracks)} tracks, {sum(len(t['shifts']) for t in tracks)} shifts → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--full-sequence", required=True, type=Path, help="Stage06.2 full_sequence run")
    parser.add_argument("--eye-qc", required=True, type=Path, help="Stage06.2 eye-observability run")
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
