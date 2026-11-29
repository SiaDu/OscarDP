"""Review figure per looker: gaze and head offsets from the anchor, human labels and machine targets."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from matplotlib.patches import Patch, Rectangle

# Same entity colours as the Stage07 figures (validated all-pairs); AWAY and closed eyes are neutrals.
COLOR = {"MICHELLE": "#257de0", "TEDDY": "#f47230", "DON": "#00b894"}
AWAY, CLOSED, MOVE = "#c4c4c4", "#4d4d4d", "#efefef"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "text.color": INK, "font.family": "DejaVu Sans"})


def lane(ax, y, start, end, color, text):
    ax.add_patch(Rectangle((start, y - 0.32), end - start, 0.64, facecolor=color, edgecolor="white", linewidth=1))
    x0, x1 = ax.get_xlim()
    inches = ax.figure.get_size_inches()[0] * ax.get_position().width
    room = (end - start) / (x1 - x0) * inches / 0.055
    if text and room >= 2:
        ink = "white" if color in (CLOSED, *COLOR.values()) else INK
        ax.text(start + (end - start) / 2, y, text if len(text) <= room else text[0], ha="center", va="center",
                fontsize=6.5, color=ink)


def human_bar(s):
    if s["kind"] == "BLINK" or s.get("form") == "CLOSED":
        return CLOSED, "closed"
    if s["kind"] == "MOVE":
        return MOVE, ""
    return COLOR.get(s["target"], AWAY), s["target"] or s["form"] or ""


def machine_bar(s):
    if s["kind"] == "SHIFT":
        return MOVE, ""
    if not s["target"]:
        return None, ""
    if s["target"] in COLOR:
        return COLOR[s["target"]], s["target"]
    return (CLOSED if s["direction"] == "DOWN_OR_CLOSED" else AWAY), s["direction"] or "AWAY"


def draw(doc, frames_path, labels, out_dir):
    """One PNG per labelled looker in out_dir."""
    out_dir.mkdir()
    frames = pq.read_table(frames_path, columns=["track_id", "movie_timestamp_sec", "gaze_yaw_deg",
                                                 "head_yaw_deg"]).to_pylist()
    calibration = {(c["unit"], c["character"]): c for c in doc["calibration"]}
    human = {(t["shot_id"], t["character"]): t for t in labels["tracks"] if t["status"] == "annotated"}
    for looker in doc["lookers"]:
        track = human.get((looker["shot_id"], looker["character"]))
        if not track:
            continue
        cal = calibration[looker["unit"], looker["character"]]
        rows = [f for f in frames if f["track_id"] in looker["tracks"]]
        start = min([s["start_s"] for s in track["segments"]] + [f["movie_timestamp_sec"] for f in rows])
        end = max([s["end_s"] for s in track["segments"]] + [f["movie_timestamp_sec"] for f in rows])
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 3.4), sharex=True,
                                          gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.08})
        for ax in (top, bottom):
            ax.set_xlim(start - 0.1, end + 0.1)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for name, offset in (cal["expected_offsets_deg"] or {}).items():
            tol = cal["tolerance_deg"][name]
            top.axhspan(offset - tol, offset + tol, color=COLOR.get(name, AWAY), alpha=0.14, linewidth=0)
            top.text(end + 0.15, offset, name, va="center", fontsize=7, color=INK)
        for key, channel, style in (("gaze_yaw_deg", "gaze", {"color": INK, "lw": 1.6}),
                                    ("head_yaw_deg", "head", {"color": INK2, "lw": 1.1, "ls": "--"})):
            anchor = cal["anchors"][channel]["deg"]
            if anchor is None:
                continue
            for tid in looker["tracks"]:
                pts = [f for f in rows if f["track_id"] == tid]
                top.plot([f["movie_timestamp_sec"] for f in pts],
                         [f[key] - anchor if f[key] is not None else float("nan") for f in pts], **style)
        top.plot([], [], color=INK, lw=1.6, label="gaze: iris + head (from its anchor)")
        top.plot([], [], color=INK2, lw=1.1, ls="--", label="head yaw (from its anchor)")
        top.set_ylabel("offset, ° (+ = image right)")
        top.grid(axis="y", color=GRID, lw=0.6)
        top.set_ylim(-70, 70)
        top.legend(loc="upper left", frameon=False, fontsize=7, ncol=2)
        top.set_title(f"{looker['shot_id']} · {looker['character']} · anchor {cal['unit']} = {cal['partner']}",
                      loc="left", fontsize=8.5)
        bottom.set_ylim(-0.6, 1.6)
        bottom.set_yticks([1, 0], ["human", "machine"])
        bottom.tick_params(axis="y", length=0)
        bottom.spines["left"].set_visible(False)
        for s in track["segments"]:
            lane(bottom, 1, s["start_s"], s["end_s"], *human_bar(s))
        for s in looker["segments"]:
            color, text = machine_bar(s)
            if color:
                lane(bottom, 0, s["start_s"], s["end_s"], color, text)
        for s in looker["shifts"]:
            bottom.plot([s["start_s"], s["start_s"]], [-0.4, 0.4], color=INK, lw=0.8)
        bottom.set_xlabel("movie time (s)")
        handles = [Patch(color=c, label=n) for n, c in COLOR.items()]
        handles += [Patch(color=AWAY, label="away / performative"), Patch(color=CLOSED, label="closed / lids"),
                    Patch(facecolor=MOVE, edgecolor=INK2, label="move / shift")]
        bottom.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=6, frameon=False,
                      fontsize=7)
        fig.savefig(Path(out_dir) / f"{looker['shot_id']}_{looker['character'].lower()}.png", dpi=200,
                    bbox_inches="tight")
        plt.close(fig)
