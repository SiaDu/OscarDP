"""Stage07 event sample: a fixed random sample of face-event review rows, with one clip each, for a precision check.

Rows come from a `face_events` run (overlapping brow events already merged). They are split into three groups
(eyelid, brow, mouth) and up to `--per-group` rows are drawn from each with a fixed seed, so the precision of each
group can be estimated from a short review. Each clip runs from `--pad` seconds before the event to `--pad` after;
a red frame marks the event window and the label names the machine's kind.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from oscardp.review_clips import clip
from oscardp.review_clips import draw as draw_groups
from oscardp.shots.transnet import sha256_file

from .face_events import review_rows

VERSION = "stage07.event_sample.v1"
GROUPS = {"eyelid": ("eyelid",), "brow": ("brow_raw", "brow_pitch_corrected", "forehead_wrinkle"),
          "mouth": ("corner_lift", "upper_lip", "lip_thickness", "protrusion")}
COLUMNS = ("sample_id", "clip", "group", "shot_id", "character", "kind", "channels", "start_s", "end_s",
           "event_in_clip_s", "speaking", "peak_z", "human_visible", "human_kind", "human_notes")


def group_of(row):
    channels = set(row["channels"].split("+"))
    return next(g for g, names in GROUPS.items() if channels & set(names))


def draw(rows, per_group, seed):
    """{group: (population, sample)}; the sample is in time order."""
    return draw_groups(rows, group_of, GROUPS, per_group, seed)


def readme(meta, sample):
    lines = [f"# {meta['sequence_id']} · 面部事件抽样审核", "",
             "机器事件的随机抽样，用来估计每类事件的精度。每行一个片段：事件前后各留 "
             f"{meta['pad_s']} s，红框标出机器认为发生动作的时段，左上角是编号和机器给的类型。", "",
             "在 `sample_review.csv` 里每行填：",
             "- `human_visible`：YES（看得到这个动作）/ NO / UNSURE",
             "- `human_kind`：看到的其实是别的动作时写上（可空）",
             "- `human_notes`：可空", "",
             "| 组 | 总条数 | 抽样 |", "| --- | --- | --- |"]
    lines += [f"| {g} | {n} | {len(s)} |" for g, (n, s) in sample.items()]
    return "\n".join(lines) + "\n"


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    events_path = args.events / "face_events.json"
    doc = json.loads(events_path.read_text(encoding="utf-8"))
    sample = draw(review_rows(doc["events"]), args.per_group, args.seed)
    meta = {"schema_version": VERSION, "movie_id": doc["movie_id"], "sequence_id": doc["sequence_id"],
            "human_verified": False, "seed": args.seed, "per_group": args.per_group, "pad_s": args.pad,
            "population": {g: n for g, (n, _) in sample.items()},
            "sources": {"face_events": {"file": str(events_path), "sha256": sha256_file(events_path)},
                        "video": {"file": str(args.video)}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        (staged / "clips").mkdir(parents=True)
        rows, n = [], 0
        for g, (_, picked) in sample.items():
            for r in picked:
                n += 1
                sid = f"s{n:02d}"
                name = f"{sid}_{r['shot_id']}_{r['kind']}.mp4"
                a, b = clip(args.video, r["start_s"], r["end_s"], f"{sid}  {r['kind']}", args.pad,
                            staged / "clips" / name)
                rows.append({"sample_id": sid, "clip": f"clips/{name}", "group": g, "shot_id": r["shot_id"],
                             "character": r["character"], "kind": r["kind"], "channels": r["channels"],
                             "start_s": round(r["start_s"], 3), "end_s": round(r["end_s"], 3),
                             "event_in_clip_s": f"{a}-{b}", "speaking": r["speaking"], "peak_z": r["peak_z"],
                             "human_visible": "", "human_kind": "", "human_notes": ""})
        with (staged / "sample_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        meta["rows"] = [{k: r[k] for k in ("sample_id", "group", "shot_id", "kind", "start_s", "end_s")} for r in rows]
        (staged / "sample.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (staged / "README.md").write_text(readme(meta, sample), encoding="utf-8")
        staged.rename(output)
    print(f"{len(rows)} sampled rows → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--events", required=True, type=Path, help="face_events run")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--per-group", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pad", type=float, default=1.0, help="seconds kept before and after the event")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
