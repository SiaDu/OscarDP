"""Freeze a reviewer's free-text shot review (`shots_review.csv` from `shot_review`) as Stage06.3 human gaze labels.

The reviewer wrote one line per piece of gaze in `human_misses`: `start-end LABEL`, in movie seconds. LABEL is a gaze
(`TEDDY -> MICHELLE`, `TED-MI`, `MI-AWAY_DOWN(HER PLATE)`), a movement (`SHIFT`), a blink (`BLINK`, `HALF_BLINK`) or
both (`SHIFT+BLINK`). Text in brackets is kept as `form_text`. AWAY gazes keep their main direction as `form`
(DOWN before UP before LEFT/RIGHT, else FRONT); left/right are the looker's own sides. The output has the schema of
`gaze_labels.json` (stage06.3.gaze_labels.v1): one track per shot and looker, segments MOVE / HOLD / BLINK.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json

VERSION = "stage06.3.gaze_labels.v1"
NAMES = {"MI": "MICHELLE", "MIC": "MICHELLE", "MICHELLE": "MICHELLE", "TED": "TEDDY", "TEDDY": "TEDDY", "DON": "DON"}
LINE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*(.*)$")
GAZE = re.compile(r"^(MICHELLE|TEDDY|DON|MIC|MI|TED)\s*(?:->|-|_)\s*(.*)$")


def parse_label(text, looker=None):
    """Free text → (kind, target, form, form_text, blink), or None for an empty label. A named looker other than
    `looker` is an error."""
    raw = text.strip()
    upper = raw.upper()
    notes = " ".join(re.findall(r"\((.*?)\)", raw)) or None
    core = re.sub(r"\(.*?\)", "", upper).strip()
    if not core:
        return None
    if re.match(r"^(SHIFT|BLINK|HALF_BLINK)", core):
        blink = "BLINK" in core
        return ("MOVE" if "SHIFT" in core else "BLINK"), None, None, notes, blink
    m = GAZE.match(core)
    named, rest = (NAMES[m.group(1)], m.group(2).strip()) if m else (None, core)
    if looker and named and named != looker:
        raise ValueError(f"{text!r}: looker is not {looker}")
    looker = looker or named
    if rest.startswith(("AWAY", "AWAR")):
        form = ("DOWN" if "DOWN" in rest else "UP" if "UP" in rest else "LEFT" if "LEFT" in rest
                else "RIGHT" if "RIGHT" in rest else "FRONT")
        return "HOLD", None, form, " ".join(x for x in (rest, notes) if x), False
    for key in ("MICHELLE", "TEDDY", "DON", "MIC", "MI", "TED"):
        if rest.startswith(key):
            if looker and NAMES[key] == looker:
                raise ValueError(f"{text!r}: looker looks at self")
            return "HOLD", NAMES[key], None, notes, False
    raise ValueError(f"Cannot read gaze label {text!r}")


def looker_of(lookers_cell):
    """`MICHELLE (partner TEDDY)` → MICHELLE; one looker per labelled shot."""
    names = [p.split("(")[0].strip() for p in lookers_cell.split(";") if p.strip()]
    return names[0] if len(names) == 1 else None


def parse_lines(lines, key, looker=None):
    """`start-end LABEL` lines of one looker → MOVE / HOLD / BLINK segments."""
    segments = []
    for n, line in enumerate(lines, 1):
        m = LINE.match(line)
        if not m:
            raise ValueError(f"{key} line {n}: {line!r}")
        parsed = parse_label(m.group(3), looker)
        if parsed is None:
            continue
        kind, target, form, form_text, blink = parsed
        segments.append({"segment_id": f"{key}_g{len(segments) + 1:03d}", "kind": kind,
                         "start_s": float(m.group(1)), "end_s": float(m.group(2)), "target": target,
                         "form": form, "form_text": form_text, "blink": blink, "certainty": None,
                         "notes": m.group(3).strip(), "sheet_lines": [n]})
    return segments


def build(rows):
    shots, tracks = [], []
    for row in rows:
        shots.append({"shot_id": row["shot_id"], "start_s": float(row["start_s"]), "end_s": float(row["end_s"])})
        lines = [ln for ln in (row.get("human_misses") or "").splitlines() if ln.strip()]
        if not lines:
            continue
        character = looker_of(row["lookers"])
        if character is None:
            raise ValueError(f"{row['shot_id']}: labels without a single looker")
        key = f"{row['shot_id']}_{character.lower()}"
        segments = parse_lines(lines, key)
        tracks.append({"track_key": key, "shot_id": row["shot_id"], "character": character, "status": "annotated",
                       "reason": None, "segments": segments})
    return shots, tracks


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with args.review.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    shots, tracks = build(rows)
    meta = json.loads((args.review.parent / "shot_review.json").read_text(encoding="utf-8"))
    doc = {"schema_version": VERSION, "movie_id": meta["movie_id"], "sequence_id": meta["sequence_id"],
           "human_verified": True, "label_source": "reviewer free-text lines in shots_review.csv (human_misses)",
           "time_basis": "movie seconds read off the review clips, start-inclusive, end-exclusive",
           "direction_frame": "left/right/up/down are the looker's own sides",
           "sources": {"sheet": {"file": str(args.review), "sha256": sha256_file(args.review)}},
           "corrections": [], "shots": shots, "tracks": tracks}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        write_json(staged / "gaze_labels.json", doc)
        staged.rename(output)
    n = sum(len(t["segments"]) for t in tracks)
    print(f"{len(tracks)} labelled tracks, {n} segments → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--review", required=True, type=Path, help="filled shots_review.csv")
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
