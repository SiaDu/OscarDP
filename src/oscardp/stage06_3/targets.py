"""Stage06.3 v2 · gaze targets from Stage06.2 v2 directions, the dominant direction and the Stage06.1 layout.

For each looker and calibration unit (a Stage06.1 camera group, else one Shot), the direction held longest is
taken to be the looker's partner (`facing_to` in the layout). Every other person in the layout is expected at the
signed bearing, seen from the looker, between the partner and that person. With the camera in front of the face the
looker's own left is image right, so the expected image offset is minus the bearing (06.1 bearings: + = own right).
A HOLD goes to the nearest expected person within TOLERANCE_DEG (or half the gap to the next person); further off
it is AWAY on the looker's LEFT or RIGHT. Head pitch beyond PITCH_DEG gives AWAY DOWN / UP, and LIDS segments are
AWAY DOWN_OR_CLOSED. Segments without iris use head yaw against a head-yaw anchor.
"""

import argparse
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_1.regions import cross, delta, dot
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.inputs import read

from .targets_figure import draw

VERSION = "stage06.3.targets.v2"
KERNEL_DEG = 5.0  # kernel width for the dominant direction
TOLERANCE_DEG = 15.0  # how far from an expected person a HOLD may lie
PITCH_DEG = 15.0  # head pitch away from the anchor that counts as DOWN / UP
TOLERANCE_S = 0.25  # a machine shift counts for a human MOVE within this distance (as in labels_001)
AWAY = "AWAY"
CHANNELS = ("gaze", "head", "pitch")


def bearing(looker, partner, other):
    """Signed plan angle from looker→partner to looker→other; + is the looker's own right (Stage06.1)."""
    forward, ray = delta(partner, looker), delta(other, looker)
    return math.degrees(math.atan2(cross(forward, ray), dot(forward, ray)))


def expected_offsets(layout, looker):
    """(partner, {person: expected image-yaw offset from the partner}), or (None, None) without a partner."""
    people = {p["person"]: p for p in layout["people"]}
    me = people.get(looker)
    partner = me.get("facing_to") if me else None
    if not me or partner not in people or not me.get("position") or not people[partner].get("position"):
        return None, None
    offsets = {partner: 0.0}
    for name, p in people.items():
        if name not in (looker, partner) and p.get("position"):
            offsets[name] = round(-bearing(me["position"], people[partner]["position"], p["position"]), 2)
    return partner, offsets


def tolerances(offsets):
    """Half the gap to the nearest other person, at most TOLERANCE_DEG."""
    return {name: min([TOLERANCE_DEG, *(abs(o - p) / 2 for other, p in offsets.items() if other != name)])
            for name, o in offsets.items()}


def mode(values, weights, kernel=KERNEL_DEG):
    """Peak of a duration-weighted Gaussian kernel density on a 0.25° grid."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    grid = np.arange(v.min() - 3 * kernel, v.max() + 3 * kernel + 0.25, 0.25)
    density = (w[None, :] * np.exp(-0.5 * ((grid[:, None] - v[None, :]) / kernel) ** 2)).sum(axis=1)
    return round(float(grid[density.argmax()]), 2)


def assign(offset, offsets, tolerance):
    """Nearest expected person within tolerance → (person, None, margin); else (AWAY, side, −distance)."""
    name = min(offsets, key=lambda n: abs(offset - offsets[n]))
    margin = round(tolerance[name] - abs(offset - offsets[name]), 2)
    if margin >= 0:
        return name, None, margin
    return AWAY, "LEFT" if offset > 0 else "RIGHT", margin


def anchors_for(segments):
    """Dominant gaze yaw, head yaw and head pitch over HOLD segments, weighted by duration."""
    out = {}
    for channel, key in zip(CHANNELS, ("gaze_yaw_deg", "head_yaw_deg", "head_pitch_deg"), strict=True):
        pairs = [(s[key], s["end_s"] - s["start_s"]) for s in segments if s["kind"] == "HOLD" and s.get(key) is not None]
        out[channel] = {"deg": mode(*zip(*pairs, strict=True)) if pairs else None,
                        "seconds": round(sum(w for _, w in pairs), 2)}
    return out


def label_segment(seg, anchors, offsets, tolerance):
    base = {"segment_id": seg["segment_id"], "kind": seg["kind"], "start_s": seg["start_s"], "end_s": seg["end_s"]}
    if seg["kind"] not in ("HOLD", "LIDS"):
        return {**base, "channel": None, "target": None, "direction": None}
    if seg["kind"] == "LIDS":
        return {**base, "channel": "lids", "target": AWAY, "direction": "DOWN_OR_CLOSED"}
    channel = next((c for c in ("gaze", "head") if seg.get(f"{c}_yaw_deg") is not None
                    and anchors[c]["deg"] is not None), None)
    if channel is None:
        return {**base, "channel": None, "target": None, "direction": None}
    offset = round(seg[f"{channel}_yaw_deg"] - anchors[channel]["deg"], 2)
    pitch = seg.get("head_pitch_deg")
    pitch = round(pitch - anchors["pitch"]["deg"], 2) if pitch is not None and anchors["pitch"]["deg"] is not None \
        else None
    out = {**base, "channel": channel, "offset_deg": offset, "pitch_offset_deg": pitch}
    if pitch is not None and abs(pitch) > PITCH_DEG:
        return {**out, "target": AWAY, "direction": "DOWN" if pitch > 0 else "UP", "margin_deg": None}
    target, direction, margin = assign(offset, offsets, tolerance)
    return {**out, "target": target, "direction": direction, "margin_deg": margin}


def with_targets(shifts, segments):
    """Each shift with the target of the labelled segment just before and just after it."""
    held = [s for s in segments if s["target"]]
    out = []
    for s in shifts:
        before = [h for h in held if h["end_s"] <= s["start_s"] + 1e-6]
        after = [h for h in held if h["start_s"] >= s["end_s"] - 1e-6]
        out.append({**s, "from": before[-1]["target"] if before else None, "to": after[0]["target"] if after else None})
    return out


def build(direction, mapping, layout):
    """Lookers with labelled segments, and the calibration record of every unit."""
    tracks = {t["track_id"]: t for t in direction["tracks"]}
    group_of = {shot: g["camera_group"] for g in layout.get("camera_groups", []) for shot in g["shot_ids"]}
    layout_of = {s["shot_id"]: s["layout_id"] for s in layout["shots"]}
    layouts = {lay["layout_id"]: lay for lay in layout["layouts"]}
    people = defaultdict(list)
    for t in mapping["tracks"]:
        if t.get("measured") and t["track_id"] in tracks and t["character"] != "UNKNOWN":
            people[t["shot_id"], t["character"]].append(t["track_id"])
    units = defaultdict(list)
    for (shot, character), ids in people.items():
        units[group_of.get(shot, shot), character, layout_of[shot]] += [s for i in ids for s in tracks[i]["segments"]]
    calibration, lookers = {}, []
    for (unit, character, layout_id), segments in sorted(units.items()):
        partner, offsets = expected_offsets(layouts[layout_id], character)
        calibration[unit, character] = {
            "unit": unit, "character": character, "layout_id": layout_id, "partner": partner,
            "shots": sorted({s for (s, c), _ in people.items() if c == character and group_of.get(s, s) == unit}),
            "anchors": anchors_for(segments), "expected_offsets_deg": offsets,
            "tolerance_deg": tolerances(offsets) if offsets else None,
        }
    for (shot, character), ids in sorted(people.items()):
        cal = calibration[group_of.get(shot, shot), character]
        segments, shifts = [], []
        for i in sorted(ids, key=lambda i: tracks[i]["segments"][0]["start_s"] if tracks[i]["segments"] else 0):
            labelled = [{"track_id": i, **(label_segment(s, cal["anchors"], cal["expected_offsets_deg"],
                                                         cal["tolerance_deg"]) if cal["partner"] else
                                           {**{k: s[k] for k in ("segment_id", "kind", "start_s", "end_s")},
                                            "channel": None, "target": None, "direction": None})}
                        for s in tracks[i]["segments"]]
            held = [s for s in labelled if s["target"]]
            last = next((s for s in reversed(segments) if s["target"]), None)
            if last and held and last["target"] != held[0]["target"]:
                # the Track broke during the turn: the shift lies in the gap between fragments
                shifts.append({"track_id": i, "shift_id": f"{i}_between", "start_s": last["end_s"],
                               "end_s": held[0]["start_s"], "steps_deg": {}, "from": last["target"],
                               "to": held[0]["target"]})
            segments += labelled
            shifts += [{"track_id": i, **s} for s in with_targets(tracks[i]["shifts"], labelled)]
        lookers.append({"shot_id": shot, "character": character, "unit": cal["unit"], "partner": cal["partner"],
                        "tracks": sorted(ids), "segments": segments, "shifts": shifts})
    return list(calibration.values()), lookers


def near(a0, a1, b0, b1, tolerance=TOLERANCE_S):
    return min(a1, b1) + tolerance > max(a0, b0)


def overlap(a0, a1, b0, b1):
    return max(0., min(a1, b1) - max(a0, b0))


def ratio(a, b):
    return round(a / b, 3) if b else None


def evaluate(lookers, labels, persons):
    """Machine shifts and targets against human MOVE/HOLD labels, by event and by time."""
    by_key = {(l["shot_id"], l["character"]): l for l in lookers}
    annotated = [t for t in labels["tracks"] if t["status"] == "annotated"]
    label_of = {(t["shot_id"], t["character"]): t for t in labels["tracks"]}
    moves = [(t, s) for t in annotated for s in t["segments"] if s["kind"] == "MOVE"]
    found, offsets = 0, []
    for t, s in moves:
        hits = [m for m in by_key.get((t["shot_id"], t["character"]), {"shifts": []})["shifts"]
                if near(s["start_s"], s["end_s"], m["start_s"], m["end_s"])]
        if hits:
            found += 1
            m = min(hits, key=lambda m: abs(m["start_s"] - s["start_s"]))
            offsets.append((m["start_s"] - s["start_s"], m["end_s"] - s["end_s"]))

    def place(looker, shift):
        track = label_of.get((looker["shot_id"], looker["character"]))
        if not track or track["status"] != "annotated":
            return "not_annotated"
        if any(s["kind"] == "MOVE" and near(s["start_s"], s["end_s"], shift["start_s"], shift["end_s"])
               for s in track["segments"]):
            return "on_human_move"
        inside = {s["kind"] for s in track["segments"]
                  if s["start_s"] <= shift["end_s"] and shift["start_s"] < s["end_s"]}
        return "inside_human_blink" if inside == {"BLINK"} else "inside_human_hold" if inside else "outside_labels"
    placed = Counter(place(l, s) for l in lookers for s in l["shifts"])

    confusion = defaultdict(float)
    per_looker = []
    for t in annotated:
        looker = by_key.get((t["shot_id"], t["character"]))
        holds = [s for s in t["segments"] if s["kind"] == "HOLD"]
        row = {"shot_id": t["shot_id"], "character": t["character"], "human_hold_s": 0., "predicted_s": 0.,
               "correct_s": 0., "human_moves": sum(s["kind"] == "MOVE" for s in t["segments"]), "shifts_found": 0}
        row["shifts_found"] = sum(any(near(s["start_s"], s["end_s"], m["start_s"], m["end_s"])
                                      for m in (looker or {"shifts": []})["shifts"])
                                  for s in t["segments"] if s["kind"] == "MOVE")
        for h in holds:
            human = h["target"] if h["target"] in persons else AWAY
            row["human_hold_s"] += h["end_s"] - h["start_s"]
            for m in (looker or {"segments": []})["segments"]:
                if not m["target"]:
                    continue
                time = overlap(h["start_s"], h["end_s"], m["start_s"], m["end_s"])
                if time:
                    confusion[human, m["target"], m["channel"]] += time
                    row["predicted_s"] += time
                    row["correct_s"] += time * (human == m["target"])
        per_looker.append({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})

    def scores(rows, denominator):
        predicted = sum(t for _, t in rows)
        correct = sum(t for ok, t in rows if ok)
        return {"seconds_predicted": round(predicted, 2), "seconds_correct": round(correct, 2),
                "accuracy": ratio(correct, predicted), "coverage": ratio(predicted, denominator)}
    person_s = sum(h["end_s"] - h["start_s"] for t in annotated for h in t["segments"]
                   if h["kind"] == "HOLD" and h["target"] in persons)
    hold_s = sum(r["human_hold_s"] for r in per_looker)
    cells = [(human, machine, channel, time) for (human, machine, channel), time in confusion.items()]
    targets = {
        # as in labels_001: machine names a person during a human HOLD on a person
        "person": scores([(h == m, t) for h, m, _, t in cells if h != AWAY and m != AWAY], person_s),
        # every human HOLD; performative looks count as AWAY
        "four_class": scores([(h == m, t) for h, m, _, t in cells], hold_s),
    }
    by_channel = {c: scores([(h == m, t) for h, m, ch, t in cells if ch == c], hold_s)
                  for c in sorted({ch for _, _, ch, _ in cells})}
    table = defaultdict(float)
    for h, m, _, t in cells:
        table[h, m] += t
    return {
        "tolerance_s": TOLERANCE_S,
        "human": {"moves": len(moves), "hold_seconds": round(hold_s, 2), "seconds_on_a_person": round(person_s, 2)},
        "move_detection": {"found_by_machine_shift": found, "recall": ratio(found, len(moves)),
                           "median_start_offset_s": round(statistics.median(a for a, _ in offsets), 2)
                           if offsets else None,
                           "median_landing_offset_s": round(statistics.median(b for _, b in offsets), 2)
                           if offsets else None},
        "machine_shifts": {"total": sum(len(l["shifts"]) for l in lookers), **dict(sorted(placed.items()))},
        "hold_target_by_time": targets, "four_class_by_channel": by_channel,
        "confusion_seconds": [{"human": h, "machine": m, "seconds": round(t, 2)} for (h, m), t in sorted(table.items())],
        "per_looker": per_looker,
    }


def readme(doc, report, previous):
    lines = [f"# {doc['sequence_id']} · Stage06.3 gaze targets ({VERSION})", "",
             "Machine candidates, not reviewed. Method: `docs/stage06_3_gaze_target.md`.", "",
             "## Calibration", "",
             "| Unit | Looker | Partner | Shots | Gaze anchor (s held) | Head anchor | Expected offsets (°) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in doc["calibration"]:
        a = c["anchors"]
        offsets = ", ".join(f"{k} {v:+.0f}" for k, v in (c["expected_offsets_deg"] or {}).items()) or "no partner"
        lines.append(f"| {c['unit']} | {c['character']} | {c['partner'] or '–'} | {len(c['shots'])} | "
                     f"{a['gaze']['deg'] if a['gaze']['deg'] is not None else '–'} ({a['gaze']['seconds']}) | "
                     f"{a['head']['deg'] if a['head']['deg'] is not None else '–'} | {offsets} |")
    if report:
        t, old = report["hold_target_by_time"], previous or {}
        moves, shifts, found = report["human"]["moves"], report["machine_shifts"], report["move_detection"]
        old_targets, old_moves = old.get("hold_target_by_time", {}), old.get("machine_moves", {})
        rows = [
            (f"Human moves found (±{TOLERANCE_S} s)", f"{found['found_by_machine_shift']}/{moves}",
             f"{old.get('move_detection', {}).get('found_by_machine_move', '–')}/{moves} (machine MOVE)"),
            ("Median start / landing vs human move (s)",
             f"{found['median_start_offset_s']} / {found['median_landing_offset_s']}",
             " · ".join(f"{k} {v['median_start_offset_s']} / {v['median_end_offset_s']}"
                        for k, v in old.get("machine_move_timing", {}).items())),
            ("Machine shifts on a human move", f"{shifts.get('on_human_move', 0)}/{shifts['total']}",
             f"{old_moves.get('on_human_move', '–')}/{old_moves.get('total', '–')}"),
            ("Person targets: coverage", t["person"]["coverage"],
             ", ".join(f"{k} {v['coverage']}" for k, v in old_targets.items())),
            ("Person targets: accuracy", t["person"]["accuracy"],
             ", ".join(f"{k} {v['accuracy']}" for k, v in old_targets.items())),
            ("All HOLDs, person or AWAY: coverage", t["four_class"]["coverage"], "–"),
            ("All HOLDs, person or AWAY: accuracy", t["four_class"]["accuracy"], "–"),
        ]
        lines += ["", "## Against `labels_001`", "",
                  "| Measure | This run | Previous (`pilot_007` units) |", "| --- | --- | --- |",
                  *(f"| {a} | {b} | {c} |" for a, b, c in rows),
                  "", "| Shot | Looker | HOLD s | Predicted s | Correct s | Moves found |",
                  "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {r['shot_id']} | {r['character']} | {r['human_hold_s']} | {r['predicted_s']} | {r['correct_s']} | "
                  f"{r['shifts_found']}/{r['human_moves']} |" for r in report["per_looker"]]
    return "\n".join([*lines, ""])


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    direction_path = args.direction / "direction_segments.json"
    direction, mapping, layout = read(direction_path), read(args.track_mapping), read(args.layout)
    if any((d["movie_id"], d["sequence_id"]) != (direction["movie_id"], direction["sequence_id"])
           for d in (mapping, layout)):
        raise ValueError("Movie or sequence differs across inputs")
    calibration, lookers = build(direction, mapping, layout)
    persons = sorted({p["person"] for lay in layout["layouts"] for p in lay["people"]})
    sources = {name: {"file": str(path), "sha256": sha256_file(path)}
               for name, path in (("direction", direction_path), ("track_mapping", args.track_mapping),
                                  ("layout", args.layout))}
    doc = {"schema_version": VERSION, "movie_id": direction["movie_id"], "sequence_id": direction["sequence_id"],
           "human_verified": False, "persons": persons,
           "method": {"anchor": "duration-weighted mode of HOLD directions per unit = partner (layout facing_to)",
                      "unit": "Stage06.1 camera group, else Shot", "kernel_deg": KERNEL_DEG,
                      "tolerance_deg": TOLERANCE_DEG, "pitch_deg": PITCH_DEG,
                      "expected_offset": "−bearing from partner (camera in front: own left = image right)"},
           "sources": sources, "calibration": calibration, "lookers": lookers}
    report = previous = None
    if args.labels:
        labels = read(args.labels)
        report = evaluate(lookers, labels, persons)
        sources["labels"] = {"file": str(args.labels), "sha256": sha256_file(args.labels)}
        old = args.labels.parent / "evaluation.json"
        previous = read(old) if old.exists() else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        write_json(staged / "gaze_targets.json", doc)
        if report:
            write_json(staged / "evaluation.json", {"schema_version": VERSION, "sources": sources,
                                                   "previous": previous and {k: previous[k] for k in (
                                                       "move_detection", "machine_moves", "machine_move_timing", "hold_target_by_time")},
                                                   **report})
        if report:
            draw(doc, args.direction / "direction_frames.parquet", labels, staged / "figures")
        (staged / "README.md").write_text(readme(doc, report, previous), encoding="utf-8")
        staged.rename(output)
    held = statistics.fmean([len(l["segments"]) for l in lookers]) if lookers else 0
    print(f"{len(lookers)} lookers, {held:.1f} segments each → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--direction", required=True, type=Path, help="Stage06.2 v2 direction run")
    parser.add_argument("--track-mapping", required=True, type=Path, help="character_track_mapping.json")
    parser.add_argument("--layout", required=True, type=Path, help="Stage06.1 scene_layout.json")
    parser.add_argument("--labels", type=Path, help="human gaze_labels.json to evaluate against (optional)")
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
