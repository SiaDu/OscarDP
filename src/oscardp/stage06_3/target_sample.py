"""Stage06.3 target sample: a fixed random sample of machine gaze targets, with one clip each, for a precision check.

Segments come from a v2 `targets` run: HOLD and LIDS segments that carry a target. They are split into three
groups: the looker's partner (the anchor direction), another person, and AWAY. Up to `--per-group` segments are drawn
from each with a fixed seed. Each clip runs from `--pad` seconds before the segment to `--pad` after; a red frame
marks the segment (at most `--max-mark` seconds) and the label names the looker and the machine's target.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from oscardp.review_clips import clip, draw
from oscardp.shots.transnet import sha256_file

VERSION = "stage06.3.target_sample.v1"
GROUPS = ("partner", "other_person", "away")
COLUMNS = ("sample_id", "clip", "group", "shot_id", "character", "machine_target", "direction", "channel",
           "start_s", "end_s", "marked_in_clip_s", "margin_deg", "human_correct", "human_target", "human_notes")


def segment_rows(doc):
    """Targeted HOLD / LIDS segments of every looker, with the group each belongs to."""
    rows = []
    for looker in doc["lookers"]:
        for s in looker["segments"]:
            if s["kind"] not in ("HOLD", "LIDS") or not s.get("target"):
                continue
            group = ("away" if s["target"] == "AWAY" else "partner" if s["target"] == looker["partner"]
                     else "other_person")
            rows.append({"group": group, "shot_id": looker["shot_id"], "character": looker["character"],
                         "track_id": s["track_id"], "segment_id": s["segment_id"], "kind": s["kind"],
                         "target": s["target"], "direction": s.get("direction") or "", "channel": s.get("channel") or "",
                         "start_s": s["start_s"], "end_s": s["end_s"], "margin_deg": s.get("margin_deg")})
    return rows


def label(sid, row):
    target = f"{row['target']} {row['direction']}".strip()
    return f"{sid}  {row['character']} -> {target}"


def readme(meta, sample):
    lines = [f"# {meta['sequence_id']} · 视线目标抽样审核", "",
             "机器视线目标的随机抽样，用来估计每类目标的精度。每行一个片段：前后各留 "
             f"{meta['pad_s']} s，红框标出机器判定的注视段（最长 {meta['max_mark_s']} s），"
             "左上角是编号、注视者和机器给的目标。AWAY 后的方向按注视者自己的左右。", "",
             "在 `sample_review.csv` 里每行填：",
             "- `human_correct`：YES（红框里确实在看这个目标）/ NO / UNSURE",
             "- `human_target`：NO 时写实际在看谁或哪个方向（MICHELLE / TEDDY / DON / DOWN / UP / LEFT / RIGHT / "
             "CLOSED），可空",
             "- `human_notes`：可空", "",
             "| 组 | 含义 | 总段数 | 抽样 |", "| --- | --- | --- | --- |"]
    meaning = {"partner": "看对话对象（主方向）", "other_person": "看另一人", "away": "看向别处"}
    lines += [f"| {g} | {meaning[g]} | {n} | {len(s)} |" for g, (n, s) in sample.items()]
    return "\n".join(lines) + "\n"


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    targets_path = args.targets / "gaze_targets.json"
    doc = json.loads(targets_path.read_text(encoding="utf-8"))
    sample = draw(segment_rows(doc), lambda r: r["group"], GROUPS, args.per_group, args.seed)
    meta = {"schema_version": VERSION, "movie_id": doc["movie_id"], "sequence_id": doc["sequence_id"],
            "human_verified": False, "seed": args.seed, "per_group": args.per_group, "pad_s": args.pad,
            "max_mark_s": args.max_mark, "population": {g: n for g, (n, _) in sample.items()},
            "sources": {"targets": {"file": str(targets_path), "sha256": sha256_file(targets_path)},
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
                name = f"{sid}_{r['shot_id']}_{r['character'].lower()}_{r['target'].lower()}.mp4"
                a, b = clip(args.video, r["start_s"], r["end_s"], label(sid, r), args.pad, staged / "clips" / name,
                            max_s=args.max_mark)
                rows.append({"sample_id": sid, "clip": f"clips/{name}", "group": g, "shot_id": r["shot_id"],
                             "character": r["character"], "machine_target": r["target"], "direction": r["direction"],
                             "channel": r["channel"], "start_s": round(r["start_s"], 3), "end_s": round(r["end_s"], 3),
                             "marked_in_clip_s": f"{a}-{b}", "margin_deg": r["margin_deg"],
                             "human_correct": "", "human_target": "", "human_notes": ""})
        with (staged / "sample_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        meta["rows"] = [{k: r[k] for k in ("sample_id", "group", "shot_id", "character", "machine_target",
                                           "start_s", "end_s")} for r in rows]
        (staged / "sample.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        (staged / "README.md").write_text(readme(meta, sample), encoding="utf-8")
        staged.rename(output)
    print(f"{len(rows)} sampled segments → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", required=True, type=Path, help="Stage06.3 v2 targets run")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--per-group", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pad", type=float, default=0.5, help="seconds kept before and after the segment")
    parser.add_argument("--max-mark", type=float, default=6.0, help="longest marked window, seconds")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
