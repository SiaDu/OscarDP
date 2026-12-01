"""Stage05 FLAME measurement: per-track Pixel3DMM fits for one selected sequence.

Pixel3DMM runs outside the repo in its own conda environment and fits FLAME to a video with one face. For each
requested track this module:

1. takes the track's frames and 68-point landmarks from Stage05.4 (static rows);
2. decodes those frames at exact PTS from the source movie, cropped to one fixed square around the whole track
   (a moving crop would look like head motion);
3. runs Pixel3DMM preprocessing, its two networks and tracking under a memory cap;
4. collects per-frame FLAME parameters into `flame_frames.parquet`, keyed by shot, track and source frame.

Fits are cached in the Pixel3DMM work directory under a hash of track, frames, crop and code version; every run
writes a new output directory. Continuous values only: events and interpretation belong to later stages.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

VERSION = "stage05.flame.v1"
CROP_MARGIN = 0.5  # widen the landmark box by this fraction of its size on each side
TRACK_SUFFIX = "_nV1_noPho_uv2000.0_n1000.0"  # folder suffix of Pixel3DMM's default tracking config
MIN_FRAMES = 16  # Pixel3DMM's joint stage needs at least one batch of frames
MIN_SIDE = 512  # smaller crops are upscaled: Pixel3DMM's face detector rejects small faces (it adds no detail)
PTS_TOLERANCE_S = 0.002
EULER = "ZYX: R = Rz(roll) · Ry(yaw) · Rx(pitch), degrees"
WEIGHTS = ("pretrained_weights/uv.ckpt", "pretrained_weights/normals.ckpt",
           "src/pixel3dmm/preprocessing/MICA/data/pretrained/mica.tar",
           "src/pixel3dmm/preprocessing/MICA/data/FLAME2020/generic_model.pkl", "configs/tracking.yaml")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------- geometry ----------

def crop_box(points, width, height, margin=CROP_MARGIN):
    """One square (x, y, side) around all landmarks of a track, widened by `margin`, kept inside the frame."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    lo, hi = pts.min(0), pts.max(0)
    side = max(hi - lo) * (1 + 2 * margin)
    side = int(min(side, width, height)) // 2 * 2
    cx, cy = (lo + hi) / 2
    x = round(min(max(cx - side / 2, 0), width - side)) // 2 * 2
    y = round(min(max(cy - side / 2, 0), height - side)) // 2 * 2
    return x, y, side


def rotation_6d(d6):
    """6D rotation (Zhou et al.) to matrix, rows b1, b2, b3 as in pytorch3d.rotation_6d_to_matrix."""
    d6 = np.asarray(d6, dtype=float)
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack((b1, b2, np.cross(b1, b2)), axis=-2)


def euler_zyx(m):
    """(pitch, yaw, roll) in degrees for R = Rz · Ry · Rx."""
    pitch = math.atan2(m[2, 1], m[2, 2])
    yaw = math.asin(max(-1., min(1., -m[2, 0])))
    roll = math.atan2(m[1, 0], m[0, 0])
    return tuple(math.degrees(a) for a in (pitch, yaw, roll))


# ---------- inputs ----------

def track_source(timeline, track_id):
    shot = next((s for s in timeline["shots"] if any(t.get("track_id") == track_id for t in s["tracks"])), None)
    if shot is None:
        raise ValueError(f"{track_id} is not in the sequence timeline")
    return shot["shot_id"], Path(shot["stage05"]["measurement"]) / "frame_features.parquet"


def track_frames(parquet, track_id):
    cols = ["movie_timestamp_sec", "global_frame_index", "landmarks_2d_valid",
            *[f"{a}_{i}" for a in "xy" for i in range(68)]]
    rows = pq.read_table(parquet, columns=cols, filters=[("track_id", "=", track_id),
                                                        ("extraction_mode", "=", "static")]).to_pylist()
    rows.sort(key=lambda r: r["movie_timestamp_sec"])
    frames = [{"movie_timestamp_sec": r["movie_timestamp_sec"], "global_frame_index": r["global_frame_index"]}
              for r in rows]
    points = [[(r[f"x_{i}"], r[f"y_{i}"]) for i in range(68)] for r in rows if r["landmarks_2d_valid"]]
    return frames, points


def video_size(video):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height", "-of", "json", str(video)], text=True)
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"]


def decode_crops(video, frames, box, out_dir, upscale_to=None):
    """Write the track's frames as 00000.png ... (fixed square crop); return the PTS-matched frame list."""
    x, y, side = box
    times = [f["movie_timestamp_sec"] for f in frames]
    a, b = times[0], times[-1]
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", "-ss", f"{max(0., a - 1):.6f}", "-copyts",
           "-noautorotate", "-i", str(video), "-map", "0:v:0", "-an", "-sn",
           "-vf", (f"trim=start={a - PTS_TOLERANCE_S:.6f}:end={b + PTS_TOLERANCE_S:.6f},crop={side}:{side}:{x}:{y},"
                   "format=rgb24,settb=AVTB,showinfo"),
           "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    run = subprocess.run(cmd, capture_output=True, check=True)
    pts = [int(n) / 1e6 for n in re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", run.stderr)]
    images = np.frombuffer(run.stdout, dtype=np.uint8).reshape(-1, side, side, 3)
    if len(pts) != len(images):
        raise ValueError("PTS and decoded frame counts differ")
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    for f in frames:
        k = min(range(len(pts)), key=lambda i: abs(pts[i] - f["movie_timestamp_sec"]))
        if abs(pts[k] - f["movie_timestamp_sec"]) > PTS_TOLERANCE_S:
            raise ValueError(f"no decoded frame at {f['movie_timestamp_sec']}")
        image = Image.fromarray(images[k])
        if upscale_to:
            image = image.resize((upscale_to, upscale_to), Image.LANCZOS)
        image.save(out_dir / f"{len(kept):05d}.png")
        kept.append({**f, "frame_index": len(kept)})
    return kept


# ---------- Pixel3DMM ----------

def pixel3dmm_paths():
    env = {}
    path = Path.home() / ".config/pixel3dmm/.env"
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"')
    return Path(env["PIXEL3DMM_PREPROCESSED_DATA"]), Path(env["PIXEL3DMM_TRACKING_OUTPUT"])


def pixel3dmm_command(code, name, frames_dir, conda, env_name, memory_max):
    script = " && ".join([
        f"cd {code}", "export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1",  # official checkpoints store an OmegaConf config
        f"python scripts/run_preprocessing.py --video_or_images_path {frames_dir}",
        f"python scripts/network_inference.py model.prediction_type=normals video_name={name}",
        f"python scripts/network_inference.py model.prediction_type=uv_map video_name={name}",
        f"python scripts/track.py video_name={name}"])
    return ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={memory_max}", "-p", "MemorySwapMax=0",
            "nice", "-n", "19", str(conda), "run", "--no-capture-output", "-n", env_name, "bash", "-c", script]


def load_frame(path):
    import torch  # only needed when collecting Pixel3DMM checkpoints
    d = torch.load(path, map_location="cpu", weights_only=False)
    return {k: np.asarray(v) for k, v in d["flame"].items()}, {k: np.asarray(v) for k, v in d["camera"].items()}


def collect(tracking_dir, frames, shot_id, track_id, character):
    """One row per frame: raw FLAME parameters plus head angles (global x neck)."""
    files = sorted((tracking_dir / "checkpoint").glob("*.frame"))
    if len(files) != len(frames):
        raise ValueError(f"{track_id}: {len(files)} fitted frames for {len(frames)} inputs")
    rows, shape = [], None
    for path, f in zip(files, frames, strict=True):
        fl, cam = load_frame(path)
        shape = fl["shape"][0]
        head = fl["R_rotation_matrix"][0] @ rotation_6d(fl["neck"][0])
        pitch, yaw, roll = euler_zyx(head)
        row = {"shot_id": shot_id, "track_id": track_id, "character": character, "frame_index": f["frame_index"],
               "global_frame_index": f["global_frame_index"], "movie_timestamp_sec": f["movie_timestamp_sec"],
               "head_pitch_deg": pitch, "head_yaw_deg": yaw, "head_roll_deg": roll,
               "jaw_pitch_deg": euler_zyx(rotation_6d(fl["jaw"][0]))[0],
               "cam_fl": float(cam["fl"].ravel()[0]), "cam_pp_x": float(cam["pp"].ravel()[0]),
               "cam_pp_y": float(cam["pp"].ravel()[1])}
        for name in ("exp", "jaw", "neck", "eyes", "eyelids", "t"):
            row |= {f"{name}_{i:03d}": float(v) for i, v in enumerate(fl[name].ravel())}
        row |= {f"R_{i}{j}": float(fl["R_rotation_matrix"][0][i, j]) for i in range(3) for j in range(3)}
        rows.append(row)
    return rows, shape


def fit_track(args, timeline, track_id, character, size, commit, log_dir):
    shot_id, parquet = track_source(timeline, track_id)
    frames, points = track_frames(parquet, track_id)
    if len(frames) < MIN_FRAMES or not points:
        return {"track_id": track_id, "shot_id": shot_id, "status": "skipped",
                "reason": f"{len(frames)} frames, {len(points)} with landmarks"}, []
    box = crop_box(points, *size)
    upscale = MIN_SIDE if box[2] < MIN_SIDE else None
    key_parts = [VERSION, commit, track_id, box, [f["global_frame_index"] for f in frames]] + ([upscale] if upscale else [])
    key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()[:10]
    name = f"{track_id}_{key}"
    preprocessed_root, tracking_root = pixel3dmm_paths()
    tracking_dir = tracking_root / f"{name}{TRACK_SUFFIX}"
    frames_dir = args.work_dir / "inputs" / name
    frames_json = args.work_dir / "inputs" / f"{name}.frames.json"  # outside the image folder: Pixel3DMM opens every file there
    cached = (tracking_dir / "checkpoint").is_dir() and len(list((tracking_dir / "checkpoint").glob("*.frame"))) == len(frames)
    started = time.time()
    log = log_dir / f"{name}.log"
    if cached:
        kept = read(frames_json)
    else:
        for stale in (frames_dir, preprocessed_root / name, tracking_dir):  # partial results of an interrupted fit
            shutil.rmtree(stale, ignore_errors=True)
        kept = decode_crops(args.video, frames, box, frames_dir, upscale)
        frames_json.write_text(json.dumps(kept))
        with log.open("w") as stream:
            subprocess.run(pixel3dmm_command(args.pixel3dmm, name, frames_dir, args.conda, args.env, args.memory_max),
                           stdout=stream, stderr=subprocess.STDOUT, check=False)
    try:
        rows, shape = collect(tracking_dir, kept, shot_id, track_id, character)
    except ValueError as error:
        raise RuntimeError(f"{error}; see {log}") from error
    return {"track_id": track_id, "shot_id": shot_id, "character": character, "status": "fitted", "cached": cached,
            "frames": len(kept), "crop_box_xy_side": box, "upscaled_to": upscale, "work_name": name,
            "tracking_dir": str(tracking_dir),
            "runtime_s": round(time.time() - started, 1), "shape": [round(float(v), 6) for v in shape]}, rows


def measurement_timeline(measurement, movie_id, sequence_id):
    """The part of a Stage06.2 timeline this module and face_regions read, built from one Stage05.4 run."""
    table = pq.read_table(Path(measurement) / "frame_features.parquet", columns=["shot_id", "track_id"])
    pairs = sorted(set(zip(table.column("shot_id").to_pylist(), table.column("track_id").to_pylist())))
    shots = {}
    for shot_id, track_id in pairs:
        shots.setdefault(shot_id, []).append({"track_id": track_id})
    return {"movie_id": movie_id, "sequence_id": sequence_id, "source": "stage05.4 measurement run",
            "shots": [{"shot_id": s, "tracks": t, "stage05": {"measurement": str(measurement)}}
                      for s, t in shots.items()]}


def run(args):
    output = args.output_dir
    if output.exists():
        raise FileExistsError(output)
    if args.full_sequence:
        timeline_path = args.full_sequence / "sequence_gaze_timeline.json"
        timeline = read(timeline_path)
    else:
        timeline_path = output / "sequence_tracks.json"
        timeline = measurement_timeline(args.measurement, args.movie_id, args.sequence_id)
    people = {t["track_id"]: t["character"] for t in read(args.track_mapping)["tracks"]}
    commit = subprocess.check_output(["git", "-C", str(args.pixel3dmm), "rev-parse", "HEAD"], text=True).strip()
    output.mkdir(parents=True)
    if not args.full_sequence:
        timeline_path.write_text(json.dumps(timeline, indent=1))
    log_dir = output / "logs"
    log_dir.mkdir()
    size = video_size(args.video)
    tracks, rows = [], []
    for track_id in args.tracks:
        try:
            record, track_rows = fit_track(args, timeline, track_id, people.get(track_id, "Unknown"), size, commit,
                                           log_dir)
        except RuntimeError as error:  # one failed fit (e.g. Pixel3DMM's detector) must not stop the other tracks
            record, track_rows = {"track_id": track_id, "status": "failed", "reason": str(error)}, []
        tracks.append(record)
        rows += track_rows
        print(f"{track_id}: {record['status']} ({record.get('frames', 0)} frames, "
              f"{'cached' if record.get('cached') else str(record.get('runtime_s', 0)) + ' s'})", flush=True)
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), output / "flame_frames.parquet")
    provenance = {
        "schema_version": VERSION, "movie_id": timeline["movie_id"], "sequence_id": timeline["sequence_id"],
        "human_verified": False, "video": {"path": str(args.video), "size": args.video.stat().st_size},
        "sources": {"timeline": str(timeline_path), "track_mapping": str(args.track_mapping)},
        "pixel3dmm": {"code": str(args.pixel3dmm), "commit": commit, "conda_env": args.env,
                      "sha256": {w: sha256_file(args.pixel3dmm / w) for w in WEIGHTS}},
        "parameters": {"CROP_MARGIN": CROP_MARGIN, "MIN_FRAMES": MIN_FRAMES, "MIN_SIDE": MIN_SIDE, "euler": EULER,
                       "memory_max": args.memory_max},
        "columns": {"exp_*": "FLAME2020 expression (100)", "jaw_*/neck_*/eyes_*": "6D rotations",
                    "R_ij": "global rotation", "t_*": "translation", "eyelids_*": "Pixel3DMM eyelid blendshapes",
                    "head_*_deg": f"global x neck, {EULER}", "jaw_pitch_deg": "jaw opening about x"},
        "tracks": tracks}
    (output / "flame_tracks.json").write_text(json.dumps(provenance, indent=1))
    fitted = [t for t in tracks if t["status"] == "fitted"]
    lines = [f"# {timeline['sequence_id']} · FLAME measurement ({VERSION})", "",
             "Per-frame Pixel3DMM FLAME fits; machine measurement, not reviewed.", "",
             "| Track | Character | Frames | Cached | Runtime s |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {t['track_id']} | {t['character']} | {t['frames']} | {t['cached']} | {t['runtime_s']} |" for t in fitted]
    lines += ["", *[f"- {t['track_id']} {t['status']}: {t['reason']}" for t in tracks if t["status"] != "fitted"]]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    home = Path.home()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--full-sequence", type=Path, help="Stage06.2 full_sequence directory")
    src.add_argument("--measurement", type=Path, help="Stage05.4 run (frame_features.parquet); needs --sequence-id")
    parser.add_argument("--movie-id", default="tt12300742")
    parser.add_argument("--sequence-id", help="with --measurement")
    parser.add_argument("--track-mapping", required=True, type=Path, help="character_track_mapping.json")
    parser.add_argument("--tracks", required=True, nargs="+", help="track IDs to fit")
    parser.add_argument("--video", required=True, type=Path, help="source movie")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pixel3dmm", type=Path, default=home / "tools/pixel3dmm")
    parser.add_argument("--work-dir", type=Path, default=home / "tools/pixel3dmm_work")
    parser.add_argument("--conda", type=Path, default=Path(shutil.which("conda") or home / "miniforge3/bin/conda"))
    parser.add_argument("--env", default="p3dmm")
    parser.add_argument("--memory-max", default="10G")
    args = parser.parse_args()
    if args.measurement and not args.sequence_id:
        parser.error("--measurement needs --sequence-id")
    run(args)


if __name__ == "__main__":
    main()
