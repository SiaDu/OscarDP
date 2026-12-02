"""Stage06.2 gaze3d · per-frame 3D gaze of every character-mapped face, with UniGaze, in each shot's camera.

Face boxes come from the Stage05 tracking runs of the sequence (`face_boxes`); camera matrices from a Stage06.1
scene3d run (VGGT intrinsics, median over a shot's key frames). `unigaze_runner.py` runs in conda env `unigaze`.
Output `gaze_frames.parquet` has one row per face box: `gaze_x/y/z` (unit direction from the face toward what it
looks at; camera axes x right, y down, z forward), the PnP head pose and face centre (mm, camera axes), and why a
row has no gaze. v2 keeps the normalised face crop upright near profile (`--roll auto`, see `unigaze_runner`);
v1 runs used the ETH-XGaze roll (`--roll eth`). Machine measurement, not reviewed.
"""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json

from .face_boxes import FPS, boxes
from .inputs import read

VERSION = "stage06.2.gaze3d.v2"


def camera_matrices(scene):
    return {sid: np.median([k["K"] for k in s["keyframes"]], axis=0).tolist() for sid, s in scene["shots"].items()}


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    timeline, mapping = read(args.timeline), read(args.mapping)
    scene_path = args.scene3d / "scene3d.json"
    scene = read(scene_path)["scene"]
    faces = boxes(timeline, mapping)
    cams = camera_matrices(scene)
    items = [{"shot_id": sid, "track_id": tid, "frame_index": f["frame_index"], "bbox_xywh": f["bbox_xywh"]}
             for (sid, tid), e in sorted(faces.items()) if sid in cams for f in e["frames"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        spec = staged / "faces.json"
        spec.write_text(json.dumps({"video": str(args.video), "fps": FPS, "camera_matrix": cams, "faces": items}),
                        encoding="utf-8")
        raw = staged / "unigaze_raw.parquet"
        runner = Path(__file__).with_name("unigaze_runner.py").resolve()
        subprocess.run(["systemd-run", "--user", "--scope", "-p", f"MemoryMax={args.memory}", "-p", "MemorySwapMax=0",
                        "nice", "-n", "19", str(args.conda), "run", "--no-capture-output", "-n", args.env, "python", str(runner),
                        "--faces", str(spec), "--output", str(raw), "--unigaze", str(args.unigaze),
                        "--model", args.model, "--roll", args.roll], check=True)
        table = pq.read_table(raw)
        who = {k: e["character"] for k, e in faces.items()}
        chars = [who[(s, t)] for s, t in zip(table.column("shot_id").to_pylist(), table.column("track_id").to_pylist(),
                                              strict=True)]
        table = table.append_column("character", pa.array(chars))
        table = table.append_column("t", pc.divide(pc.cast(table.column("frame_index"), pa.float64()), FPS))
        pq.write_table(table, staged / "gaze_frames.parquet")
        rows = table.to_pylist()
        per_track = Counter((r["shot_id"], r["track_id"], r["character"], r["ok"]) for r in rows)
        reasons = Counter(r["reason"] for r in rows if not r["ok"])
        doc = {"schema_version": VERSION, "movie_id": timeline["movie_id"], "sequence_id": timeline["sequence_id"],
               "human_verified": False, "model": args.model, "crop_roll": args.roll, "faces": len(rows),
               "with_gaze": sum(r["ok"] for r in rows), "no_gaze_reasons": dict(reasons),
               "gaze_axes": "unit direction face → target, camera x right, y down, z forward",
               "sources": {"timeline": {"file": str(args.timeline), "sha256": sha256_file(args.timeline)},
                           "mapping": {"file": str(args.mapping), "sha256": sha256_file(args.mapping)},
                           "scene3d": {"file": str(scene_path), "sha256": sha256_file(scene_path)},
                           "video": {"file": str(args.video)}, "unigaze": {"checkout": str(args.unigaze)}}}
        write_json(staged / "gaze3d.json", doc)
        lines = [f"# {doc['sequence_id']} · Stage06.2 gaze3d ({VERSION})", "",
                 f"UniGaze `{args.model}` (crop roll `{args.roll}`) on {len(rows)} face boxes; {doc['with_gaze']} with gaze. "
                 f"No gaze: {dict(reasons)}. `unigaze_raw/` holds a few normalised face crops per Track.", "",
                 "| Shot | Track | Character | Faces | With gaze |", "| --- | --- | --- | --- | --- |"]
        tracks = sorted({k[:3] for k in per_track})
        lines += [f"| {s} | {t} | {c} | {per_track[(s, t, c, True)] + per_track[(s, t, c, False)]} | "
                  f"{per_track[(s, t, c, True)]} |" for s, t, c in tracks]
        (staged / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        staged.rename(output)
    print(f"{doc['with_gaze']}/{len(rows)} faces with gaze → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timeline", required=True, type=Path, help="Stage06.2 sequence_gaze_timeline.json")
    parser.add_argument("--mapping", required=True, type=Path, help="character_track_mapping.json")
    parser.add_argument("--scene3d", required=True, type=Path, help="Stage06.1 scene3d run")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--unigaze", type=Path, default=Path.home() / "tools" / "unigaze")
    parser.add_argument("--model", default="unigaze_h14_joint")
    parser.add_argument("--conda", type=Path, default=Path(shutil.which("conda") or Path.home() / "miniforge3/bin/conda"))
    parser.add_argument("--env", default="unigaze")
    parser.add_argument("--roll", choices=("auto", "eth", "upright"), default="auto",
                        help="normalised crop roll: ETH-XGaze, upright near profile (auto); ETH-XGaze only (eth); "
                             "head down axis only (upright)")
    parser.add_argument("--memory", default="7G", help="MemoryMax for the UniGaze process")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
