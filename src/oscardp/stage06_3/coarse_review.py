"""Stage06.3 coarse review: blind clips for a few shots and a one-column sheet, frozen as coarse gaze labels.

`sheet` draws up to `--per-looker` (shot, looker) rows per character, seeded, among mapped Tracks with at least
`--min-s` seconds of face boxes. Each clip is the whole shot with the shot id and running movie time only; no machine
output is shown. In `coarse_review.csv` the reviewer writes, per row, only when the looker is NOT looking at
another person (`not_looking`) and stretches they cannot judge (`unsure`), as `start-end` movie seconds,
separated by `;` or new lines, each ≥ 0.3 s; blinks are ignored. A word after a range (DOWN, UP, LEFT, RIGHT) is
kept as the direction. A different person can be named after a range (`4530.2-4531.0 TEDDY`). A bare `YES` in
`not_looking` means the whole shot; `NO` or other text without ranges is kept as a note.

A reviewer may instead write fine lines in `notes`, one per piece, in the `review_labels` format
(`4559.64-4561.05 MIC-DON`, `BLINK`, `SHIFT`, `MIC-AWAY_DOWN`). A row with such lines is taken from them alone and
marked `granularity: fine`.

`labels` turns the filled sheet into `gaze_labels.json` (stage06.3.gaze_labels.v1). A coarse row's span is a HOLD
on the other person (the only other mapped character; with more, every looked-at person must be written), minus
`not_looking` (HOLD AWAY, or the named person), minus `unsure` (left out). Each track records its `granularity`;
`score` merges DOWN into AWAY for coarse tracks.
"""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from oscardp.review_clips import draw
from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.face_boxes import FPS, boxes, shots
from oscardp.stage06_2.inputs import read

from .review_labels import LINE, NAMES, parse_lines
from .shot_review import time_text

VERSION = "stage06.3.coarse_review.v1"
LABELS_VERSION = "stage06.3.gaze_labels.v1"
COLUMNS = ("shot_id", "looker", "other", "clip", "start_s", "end_s", "not_looking", "unsure", "notes")
RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*[-–~]\s*(\d+(?:\.\d+)?)\s*([A-Za-z_]*)")
DIRECTIONS = ("DOWN", "UP", "LEFT", "RIGHT")


def candidates(timeline, mapping, min_s):
    """[(shot, looker) rows] with at least min_s seconds of mapped face boxes."""
    spans = {s["shot_id"]: s for s in shots(timeline)}
    frames = {}
    for (sid, _), entry in boxes(timeline, mapping).items():
        frames.setdefault((sid, entry["character"]), set()).update(f["frame_index"] for f in entry["frames"])
    return [{"shot_id": sid, "looker": who, "start_s": spans[sid]["start_s"], "end_s": spans[sid]["end_s"]}
            for (sid, who), f in sorted(frames.items()) if len(f) / FPS >= min_s]


def ranges(text):
    """'a-b WORD; c-d' → [(a, b, WORD or None)] in movie seconds."""
    out = []
    for a, b, word in RANGE.findall(text or ""):
        a, b = float(a), float(b)
        if b <= a:
            raise ValueError(f"empty range {a}-{b}")
        word = word.upper()
        out.append((a, b, NAMES.get(word, word) or None))
    return sorted(out)


def row_segments(row):
    """HOLD segments of one filled sheet row; unsure time is left out."""
    start, end, other = float(row["start_s"]), float(row["end_s"]), row["other"] or None
    marks = [(a, b, "AWAY" if (w is None or w in DIRECTIONS) else w, w if w in DIRECTIONS else None)
             for a, b, w in ranges(row["not_looking"])]
    if not marks and (row["not_looking"] or "").strip().upper() == "YES":
        marks = [(start, end, "AWAY", None)]
    marks += [(a, b, None, None) for a, b, _ in ranges(row["unsure"])]
    cuts = sorted({start, end, *(min(max(x, start), end) for a, b, *_ in marks for x in (a, b))})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        mid = (a + b) / 2
        hit = [m for m in marks if m[0] <= mid < m[1]]
        if any(m[2] is None for m in hit):
            continue
        if hit:
            target, form = hit[0][2], hit[0][3]
        elif other:
            target, form = other, None
        else:
            raise ValueError(f"{row['shot_id']} {row['looker']}: no single other person; write every look")
        if out and out[-1]["target"] == target and out[-1]["form"] == form and abs(out[-1]["end_s"] - a) < 1e-6:
            out[-1]["end_s"] = b
        else:
            out.append({"kind": "HOLD", "start_s": round(a, 3), "end_s": round(b, 3), "form": form,
                        "target": None if target == "AWAY" else target})
    return out


def sheet(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    timeline, mapping = read(args.timeline), read(args.mapping)
    people = sorted({t["character"] for t in mapping["tracks"] if t.get("character") not in (None, "UNKNOWN")})
    rows = candidates(timeline, mapping, args.min_s)
    picked = draw(rows, lambda r: r["looker"], people, args.per_looker, args.seed)
    chosen = sorted((r for _, sample in picked.values() for r in sample), key=lambda r: (r["start_s"], r["looker"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        (staged / "clips").mkdir(parents=True)
        lines = []
        for r in chosen:
            name = f"{r['shot_id']}.mp4"
            path = staged / "clips" / name
            if not path.exists():
                vf = f"scale=960:-2,{time_text(r['shot_id'], r['start_s'])}"
                subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{r['start_s']:.3f}", "-t",
                                f"{r['end_s'] - r['start_s']:.3f}", "-i", str(args.video), "-vf", vf, "-c:v",
                                "libx264", "-crf", "20", "-preset", "fast", "-c:a", "aac", "-b:a", "96k", "-y",
                                str(path)], check=True)
            others = [p for p in people if p != r["looker"]]
            lines.append({"shot_id": r["shot_id"], "looker": r["looker"], "other": others[0] if len(others) == 1 else "",
                          "clip": f"clips/{name}", "start_s": round(r["start_s"], 2), "end_s": round(r["end_s"], 2),
                          "not_looking": "", "unsure": "", "notes": ""})
        with (staged / "coarse_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(lines)
        meta = {"schema_version": VERSION, "movie_id": timeline["movie_id"], "sequence_id": timeline["sequence_id"],
                "human_verified": False, "seed": args.seed, "per_looker": args.per_looker, "min_s": args.min_s,
                "population": {g: n for g, (n, _) in picked.items()}, "rows": len(lines),
                "sources": {"timeline": {"file": str(args.timeline), "sha256": sha256_file(args.timeline)},
                            "mapping": {"file": str(args.mapping), "sha256": sha256_file(args.mapping)},
                            "video": {"file": str(args.video)}}}
        write_json(staged / "coarse_review.json", meta)
        (staged / "README.md").write_text(readme(meta, lines), encoding="utf-8")
        staged.rename(output)
    print(f"{len(lines)} rows, {len({r['clip'] for r in lines})} clips → {output}")


def readme(meta, lines):
    total = sum(r["end_s"] - r["start_s"] for r in lines)
    return "\n".join([
        f"# {meta['sequence_id']} · 粗标（{len(lines)} 行，共 {total:.0f} s 画面）", "",
        "每行一个镜头里的一个人。视频只有镜头号和正片时间（秒），不显示机器结果。", "",
        "在 `coarse_review.csv` 里只填：",
        "- `not_looking`：这个人**没在看对方**的时间段，例如 `4530.2-4531.0; 4533.5-4534.4 DOWN`。"
        "看向另一个人时写名字，例如 `4530.2-4531.0 TEDDY`。",
        "- `unsure`：看不清、判断不了的时间段（可空）。",
        "- 其余时间都算在看对方（`other` 列）。每段至少 0.3 s，眨眼不用管。`notes` 可空。", ""]) + "\n"


def labels(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    meta = read(args.review / "coarse_review.json")
    with (args.review / "coarse_review.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    tracks = []
    for row in rows:
        key = f"{row['shot_id']}_{row['looker'].lower()}"
        lines = [ln for ln in (row.get("notes") or "").splitlines() if ln.strip()]
        if any(LINE.match(ln) for ln in lines):
            granularity, segs, notes = "fine", parse_lines(lines, key, row["looker"]), None
        else:
            granularity, segs, notes = "coarse", row_segments(row), row.get("notes") or None
            for n, s in enumerate(segs, 1):
                s.update(segment_id=f"{key}_c{n:03d}", blink=False, certainty=None, form_text=None, notes=None)
        said = "; ".join(f"{c}: {row[c].strip()}" for c in ("not_looking", "unsure") if (row.get(c) or "").strip())
        tracks.append({"track_key": key, "shot_id": row["shot_id"], "character": row["looker"], "status": "annotated",
                       "reason": None, "granularity": granularity, "sheet_columns": said or None, "notes": notes,
                       "segments": segs})
    kinds = {t["granularity"] for t in tracks}
    sheet_path = args.review / "coarse_review.csv"
    doc = {"schema_version": LABELS_VERSION, "movie_id": meta["movie_id"], "sequence_id": meta["sequence_id"],
           "human_verified": True, "granularity": kinds.pop() if len(kinds) == 1 else "mixed",
           "label_source": "coarse_review",
           "time_basis": "movie seconds", "direction_frame": "looker's own left / right",
           "sources": {"sheet": {"file": str(sheet_path), "sha256": sha256_file(sheet_path)}},
           "corrections": [], "shots": sorted({r["shot_id"] for r in rows}), "tracks": tracks}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "gaze_labels.json", doc)
    print(f"{len(tracks)} tracks ({doc['granularity']}) → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sheet", help="blind clips and an empty coarse sheet")
    s.add_argument("--timeline", required=True, type=Path)
    s.add_argument("--mapping", required=True, type=Path)
    s.add_argument("--video", required=True, type=Path)
    s.add_argument("--output-dir", required=True, type=Path)
    s.add_argument("--per-looker", type=int, default=4)
    s.add_argument("--min-s", type=float, default=2.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=sheet)
    lab = sub.add_parser("labels", help="filled sheet → gaze_labels.json")
    lab.add_argument("--review", required=True, type=Path, help="coarse_review run")
    lab.add_argument("--output-dir", required=True, type=Path)
    lab.set_defaults(func=labels)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
