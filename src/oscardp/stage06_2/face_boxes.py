"""Per-frame face boxes of the character-mapped Tracks of a sequence, read from their Stage05 tracking runs.

Each Track in the Stage06.2 sequence timeline names its Stage05 identity namespace; that run's
`identity_clusters.json` names the tracking run (`source_corrected_run`) whose `face_detections.jsonl` holds the
boxes. Track IDs are unique within one tracking run only, so the run is resolved per Track.
"""

import json
from pathlib import Path

FPS = 24000 / 1001


def shots(timeline):
    return [{"shot_id": s["shot_id"], "start_s": s["stage01_temporal"]["start"], "end_s": s["stage01_temporal"]["end"],
             "start_frame": s["stage01_temporal"]["start_frame"], "end_frame": s["stage01_temporal"]["end_frame"]}
            for s in timeline["shots"]]


def characters(mapping):
    """{(shot_id, track_id): character} for measured Tracks mapped to a named character."""
    return {(t["shot_id"], t["track_id"]): t["character"] for t in mapping["tracks"]
            if t.get("measured") and t["character"] not in (None, "UNKNOWN")}


def tracking_run(namespace, repo):
    path = Path(namespace)
    if not path.is_absolute():
        path = repo / path
    clusters = json.loads((path / "identity_clusters.json").read_text(encoding="utf-8"))
    run = Path(clusters["source_corrected_run"])
    return run if run.is_absolute() else repo / run


def boxes(timeline, mapping, repo=Path(".")):
    """{(shot_id, track_id): {"character", "frames": [{frame_index, t, bbox_xywh, score}]}} in frame order."""
    named = characters(mapping)
    runs = {}
    for shot in timeline["shots"]:
        for track in shot["tracks"]:
            key = (shot["shot_id"], track["track_id"])
            if key in named and track.get("identity_namespace"):
                runs.setdefault(tracking_run(track["identity_namespace"], repo), set()).add(key)
    out = {}
    for run, keys in runs.items():
        with (run / "face_detections.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                key = (r["shot_id"], r["track_id"])
                if key not in keys or r.get("detection_status", "observed") != "observed":
                    continue
                entry = out.setdefault(key, {"character": named[key], "run": str(run), "frames": []})
                entry["frames"].append({"frame_index": r["frame_index"], "t": r["timestamp_sec"],
                                        "bbox_xywh": r["bbox_xywh"], "score": r.get("detection_score")})
    for entry in out.values():
        entry["frames"].sort(key=lambda f: f["frame_index"])
    return out
