"""Stage06.3 shot review: one clip per shot with the machine's gaze target written on every frame, for finding misses.

Reads a v2 `targets` run and, through its direction run, the sequence timeline for the Stage01 shot spans. Each clip
covers its whole shot. The top line shows the shot and the running movie time (seconds); one line per looker shows the
machine's current label. A red frame marks time when the machine says a looker is not looking at the partner
(another person or AWAY). The reviewer writes misses and wrong red stretches by movie time in `shots_review.csv`.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from oscardp.review_clips import FONT
from oscardp.shots.transnet import sha256_file

VERSION = "stage06.3.shot_review.v1"
COLUMNS = ("shot_id", "clip", "start_s", "end_s", "lookers", "machine_red", "human_misses", "human_wrong",
           "human_notes")
STYLE = f"fontfile={FONT}:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:x=16"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def segment_label(character, segment, partner):
    """(label, red) for one machine segment."""
    kind, target = segment["kind"], segment.get("target")
    if partner is None:
        return f"{character}  not judged (no partner)", False
    if kind == "SHIFT":
        return f"{character}  shift", False
    if kind == "GAP":
        return f"{character}  no measure", False
    if not target:
        return f"{character} -> ?", False
    return f"{character} -> {target} {segment.get('direction') or ''}".strip(), target != partner


def looker_spans(looker, start, end):
    """[(a, b, label, red)] covering [start, end): machine segments, 'no track' elsewhere, equal labels merged."""
    spans, t = [], start
    for s in sorted(looker["segments"], key=lambda s: s["start_s"]):
        a, b = max(start, s["start_s"]), min(end, s["end_s"])
        if b <= a:
            continue
        if a > t:
            spans.append((t, a, f"{looker['character']}  no track", False))
        spans.append((a, b, *segment_label(looker["character"], s, looker["partner"])))
        t = max(t, b)
    if t < end:
        spans.append((t, end, f"{looker['character']}  no track", False))
    merged = []
    for span in spans:
        if merged and merged[-1][2:] == span[2:] and abs(merged[-1][1] - span[0]) < 1e-6:
            merged[-1] = (merged[-1][0], span[1], *span[2:])
        else:
            merged.append(span)
    return merged


def time_text(shot_id, start):
    clock = (f"%{{eif\\:floor(t+{start:.3f})\\:d}}.%{{eif\\:mod(floor((t+{start:.3f})*100)\\,100)\\:d\\:2}} s")
    return f"drawtext={STYLE}:y=16:text='{shot_id}   {clock}'"


def filter_graph(shot_id, start, rows):
    """rows: [[(a, b, label, red)] per looker] in movie seconds → filter script text."""
    parts = ["scale=960:-2", time_text(shot_id, start)]
    if not rows:
        parts.append(f"drawtext={STYLE}:y=54:text='no tracked face'")
    for i, spans in enumerate(rows):
        for a, b, text, red in spans:
            when = f"between(t,{a - start:.3f},{b - start:.3f})"
            parts.append(f"drawtext={STYLE}:y={54 + 38 * i}:text='{text}':enable='{when}'")
            if red:
                parts.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=red@0.9:t=10:enable='{when}'")
    return ",\n".join(parts) + "\n"


def red_summary(rows):
    return "; ".join(f"{a:.2f}-{b:.2f} {text}" for spans in rows for a, b, text, red in spans if red)


def readme(meta):
    return "\n".join([
        f"# {meta['sequence_id']} · 视线目标逐镜头审核", "",
        "每个镜头一段完整视频。左上第一行是镜头号和正片时间（秒），下面每个注视者一行，是机器当前的判断：",
        "", "| 文字 | 含义 |", "| --- | --- |",
        "| `TEDDY -> MICHELLE` | 机器判 Teddy 在看 Michelle |",
        "| `-> AWAY UP / DOWN / LEFT / RIGHT` | 看向别处；左右按注视者自己的方向 |",
        "| `-> ?` | 稳定注视但对不上任何人或方向 |",
        "| `shift` | 机器认为视线正在转移 |",
        "| `no measure` / `no track` | 这段没有测量 / 没有跟踪到这张脸 |",
        "| `not judged (no partner)` | 布局里没有对话对象的角色（Don），不判定 |", "",
        "红框：机器判为没在看对话对象（看另一人或看别处）。", "",
        "在 `shots_review.csv` 里每个镜头一行，时间用画面上的正片秒：",
        "- `human_misses`：机器漏掉的，例如 `3790.2-3791.0 TEDDY->DON; 3795.0-3795.6 MICHELLE->DOWN`",
        "- `human_wrong`：红框或文字判错的，例如 `3781.2-3782.2 实际在看 MICHELLE`",
        "- `human_notes`：可空", "",
        "`machine_red` 列出了机器的红框时段，方便对照。", ""])


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    targets_path = args.targets / "gaze_targets.json"
    doc = read(targets_path)
    timeline_path = Path(read(doc["sources"]["direction"]["file"])["sources"]["timeline"]["file"])
    shots = read(timeline_path)["shots"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        (staged / "clips").mkdir(parents=True)
        rows = []
        for shot in shots:
            sid, span = shot["shot_id"], shot["stage01_temporal"]
            start, end = span["start"], span["end"]
            lookers = [lk for lk in doc["lookers"] if lk["shot_id"] == sid]
            spans = [looker_spans(lk, start, end) for lk in lookers]
            script = Path(temp) / f"{sid}.txt"
            script.write_text(filter_graph(sid, start, spans), encoding="utf-8")
            name = f"{sid}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                            "-i", str(args.video), "-filter_script:v", str(script), "-c:v", "libx264", "-crf", "20",
                            "-preset", "fast", "-c:a", "aac", "-b:a", "96k", "-y", str(staged / "clips" / name)],
                           check=True)
            rows.append({"shot_id": sid, "clip": f"clips/{name}", "start_s": round(start, 2), "end_s": round(end, 2),
                         "lookers": "; ".join(f"{lk['character']} (partner {lk['partner']})" for lk in lookers),
                         "machine_red": red_summary(spans), "human_misses": "", "human_wrong": "", "human_notes": ""})
        with (staged / "shots_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        meta = {"schema_version": VERSION, "movie_id": doc["movie_id"], "sequence_id": doc["sequence_id"],
                "human_verified": False, "shots": len(rows),
                "sources": {"targets": {"file": str(targets_path), "sha256": sha256_file(targets_path)},
                            "timeline": {"file": str(timeline_path), "sha256": sha256_file(timeline_path)},
                            "video": {"file": str(args.video)}}}
        (staged / "shot_review.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (staged / "README.md").write_text(readme(meta), encoding="utf-8")
        staged.rename(output)
    print(f"{len(rows)} shot clips → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", required=True, type=Path, help="Stage06.3 v2 targets run")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
