"""Score Stage06.3 gaze targets against human gaze labels, by time, for any number of runs.

Human HOLD time is scored; MOVE and BLINK time (and CLOSED holds) is left out. Classes: a person's name, DOWN
(the human's AWAY DOWN, e.g. the plate, and the machine's TABLE or AWAY DOWN) and AWAY (any other direction).
A machine segment without a target (SHIFT, GAP, UNSURE, not judged) predicts nothing at that time.

Coarse labels (`granularity: coarse` on the file or the track, from `coarse_review`) only say whether someone looks
at a person, so DOWN is merged into AWAY for both sides. `--coarse` merges DOWN into AWAY for every track.

- coverage: share of human HOLD time the machine gives a class
- accuracy: share of that predicted time where the class is right
- strict: right time over all human HOLD time (unpredicted time counts as wrong)
"""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.inputs import read

VERSION = "stage06.3.score.v1"
STEP_S = 0.01
DOWN, AWAY = "DOWN", "AWAY"


def human_class(segment):
    if segment["kind"] != "HOLD" or segment.get("form") == "CLOSED":
        return None
    if segment.get("target"):
        return segment["target"]
    return DOWN if segment.get("form") == "DOWN" else AWAY


def machine_class(segment):
    target = segment.get("target")
    if not target or target == "UNSURE":
        return None
    if target == "TABLE":
        return DOWN
    if target == "AWAY":
        return DOWN if "DOWN" in (segment.get("direction") or "") else AWAY
    return target


def at(segments, t):
    for s in segments:
        if s["start_s"] <= t < s["end_s"]:
            return s
    return None


def ratio(a, b):
    return round(a / b, 3) if b else None


def score(labels, lookers, coarse=False):
    def merged(cls, track):
        down = coarse or track.get("granularity", labels.get("granularity")) == "coarse"
        return AWAY if down and cls == DOWN else cls

    machine = defaultdict(list)
    for looker in lookers:
        machine[looker["shot_id"], looker["character"]] += looker["segments"]
    confusion = defaultdict(float)
    rows = []
    for track in labels["tracks"]:
        if track["status"] != "annotated":
            continue
        segs = sorted(machine.get((track["shot_id"], track["character"]), []), key=lambda s: s["start_s"])
        skip = [(s["start_s"], s["end_s"]) for s in track["segments"] if s["kind"] in ("MOVE", "BLINK")]
        row = {"shot_id": track["shot_id"], "character": track["character"], "hold_s": 0., "predicted_s": 0.,
               "correct_s": 0.}
        for h in track["segments"]:
            cls = merged(human_class(h), track)
            if cls is None:
                continue
            n = int(round((h["end_s"] - h["start_s"]) / STEP_S))
            for i in range(n):
                t = h["start_s"] + (i + 0.5) * STEP_S
                if any(a <= t < b for a, b in skip):
                    continue
                m = at(segs, t)
                guess = merged(machine_class(m), track) if m else None
                row["hold_s"] += STEP_S
                confusion[cls, guess or "-"] += STEP_S
                if guess:
                    row["predicted_s"] += STEP_S
                    row["correct_s"] += STEP_S * (guess == cls)
        rows.append(row)
    hold = sum(r["hold_s"] for r in rows)
    predicted = sum(r["predicted_s"] for r in rows)
    correct = sum(r["correct_s"] for r in rows)

    def by_human(test):
        cells = {(h, m): t for (h, m), t in confusion.items() if test(h)}
        total = sum(cells.values())
        pred = sum(t for (h, m), t in cells.items() if m != "-")
        right = sum(t for (h, m), t in cells.items() if m == h)
        return {"hold_s": round(total, 2), "coverage": ratio(pred, total), "accuracy": ratio(right, pred),
                "strict": ratio(right, total)}
    return {
        "overall": {"hold_s": round(hold, 2), "coverage": ratio(predicted, hold), "accuracy": ratio(correct, predicted),
                    "strict": ratio(correct, hold)},
        "by_human_class": {"person": by_human(lambda h: h not in (DOWN, AWAY)), "down": by_human(lambda h: h == DOWN),
                           "away": by_human(lambda h: h == AWAY)},
        "confusion_s": [{"human": h, "machine": m, "seconds": round(t, 2)} for (h, m), t in sorted(confusion.items())],
        "per_looker": [{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()} for r in rows],
    }


def readme(doc):
    lines = [f"# {doc['sequence_id']} · gaze target scores ({VERSION})", "",
             f"Labels: `{doc['labels']['file']}`. Human HOLD time only; MOVE and BLINK left out. "
             f"DOWN merged into AWAY: {doc['down_merged_into_away']}.", "",
             "| Run | HOLD s | Coverage | Accuracy | Strict | Person acc. | DOWN strict | AWAY strict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in doc["runs"].items():
        o, c = r["overall"], r["by_human_class"]
        lines.append(f"| {name} | {o['hold_s']} | {o['coverage']} | {o['accuracy']} | {o['strict']} | "
                     f"{c['person']['accuracy']} | {c['down']['strict']} | {c['away']['strict']} |")
    for name, r in doc["runs"].items():
        lines += ["", f"## {name}", "", "| Shot | Looker | HOLD s | Predicted s | Correct s |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {p['shot_id']} | {p['character']} | {p['hold_s']} | {p['predicted_s']} | {p['correct_s']} |"
                  for p in r["per_looker"]]
        lines += ["", "Confusion (human → machine, s): " + "; ".join(
            f"{c['human']}→{c['machine']} {c['seconds']}" for c in r["confusion_s"] if c["seconds"] >= 0.3)]
    return "\n".join(lines) + "\n"


COLOURS = {"MICHELLE": "#d35400", "TEDDY": "#2471a3", "DON": "#27ae60", DOWN: "#7f8c8d", AWAY: "#c39bd3"}


def figure(labels, docs, path):
    """One panel per labelled looker: the human row, then one row per run, coloured by class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    tracks = [t for t in labels["tracks"] if t["status"] == "annotated"]
    rows = ["human", *docs]
    fig, axes = plt.subplots(len(tracks), 1, figsize=(14, 0.55 * len(rows) * len(tracks) + 1), squeeze=False)
    for ax, track in zip(axes[:, 0], tracks, strict=True):
        key = (track["shot_id"], track["character"])
        bars = {"human": [(s["start_s"], s["end_s"], human_class(s) or ("MOVE" if s["kind"] == "MOVE" else "BLINK"))
                          for s in track["segments"]]}
        for name, doc in docs.items():
            bars[name] = [(s["start_s"], s["end_s"], machine_class(s)) for lk in doc["lookers"]
                          if (lk["shot_id"], lk["character"]) == key for s in lk["segments"]]
        lo = min(s["start_s"] for s in track["segments"])
        hi = max(s["end_s"] for s in track["segments"])
        for y, name in enumerate(rows):
            for a, b, cls in bars[name]:
                if cls is None or b <= lo or a >= hi:
                    continue
                colour = COLOURS.get(cls, "white")
                hatch = "//" if cls in ("MOVE", "BLINK") else None
                ax.barh(y, min(b, hi) - max(a, lo), left=max(a, lo), color=colour, edgecolor="#555" if hatch else colour,
                        hatch=hatch, height=0.8, linewidth=0.3)
        ax.set_yticks(range(len(rows)), rows, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(lo, hi)
        ax.set_title(f"{track['shot_id']} · {track['character']}", fontsize=8, loc="left")
        ax.tick_params(axis="x", labelsize=7)
    handles = [Patch(color=c, label=k) for k, c in COLOURS.items()] + [Patch(facecolor="white", hatch="//",
                                                                              edgecolor="#555", label="MOVE / BLINK")]
    fig.legend(handles=handles, loc="upper right", fontsize=8, ncol=len(handles))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    labels = read(args.labels)
    runs, sources, docs = {}, {"labels": {"file": str(args.labels), "sha256": sha256_file(args.labels)}}, {}
    for item in args.run:
        name, path = item.split("=", 1)
        path = Path(path)
        doc = read(path)
        if doc["sequence_id"] != labels["sequence_id"]:
            raise ValueError(f"{path}: sequence {doc['sequence_id']} is not {labels['sequence_id']}")
        runs[name] = {"file": str(path), "sha256": sha256_file(path), **score(labels, doc["lookers"], args.coarse)}
        docs[name] = doc
    doc = {"schema_version": VERSION, "movie_id": labels["movie_id"], "sequence_id": labels["sequence_id"],
           "labels": sources["labels"], "granularity": labels.get("granularity", "fine"),
           "down_merged_into_away": "all tracks" if args.coarse else "coarse tracks", "step_s": STEP_S,
           "runs": runs}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        write_json(staged / "score.json", doc)
        (staged / "README.md").write_text(readme(doc), encoding="utf-8")
        figure(labels, docs, staged / "timeline.png")
        staged.rename(output)
    for name, r in runs.items():
        o = r["overall"]
        print(f"{name}: coverage {o['coverage']} accuracy {o['accuracy']} strict {o['strict']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, type=Path, help="gaze_labels.json")
    parser.add_argument("--run", required=True, action="append", help="name=path/to/gaze_targets.json (repeatable)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--coarse", action="store_true", help="merge DOWN into AWAY for every track")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
