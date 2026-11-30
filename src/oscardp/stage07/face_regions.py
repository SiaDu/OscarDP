"""Stage07 face regions: per-frame region measures on every FLAME track, the input to `face_events`.

Geometry: 68 landmarks on a mean-shape FLAME head with no global or neck rotation (expression and jaw only), from the
Stage05 Pixel3DMM fit, computed by `flame_landmarks_runner.py` in the `artalk` env. The same is done for ARTalk's
speech-driven prediction (`articulation predict`), so during the character's own speech each lower-face measure also
has a residual after generic articulation (per-actor lag, offset and gain, as in `articulation compare`).

Brow height is reported three ways: raw; corrected for head pitch (per-track linear fit), because pitch leaks into
the expression code; and as forehead wrinkle texture from the pixels, which pitch does not move. The eyelid value is
FLAME's (mean of both eyes; higher is more closed). Continuous values only.
"""

import argparse
import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from oscardp.shots.transnet import sha256_file
from oscardp.stage05.flame import PTS_TOLERANCE_S, track_source, video_size
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.inputs import read

from .articulation import EMBEDDING, at, env_command, inside, own_speech, pearson

VERSION = "stage07.face_regions.v1"
RUNNER = Path(__file__).with_name("flame_landmarks_runner.py")
BROW, EYE_CORNERS = [19, 20, 23, 24], [36, 39, 42, 45]
LOWER = ("corner_lift_mm", "upper_lip_mm", "lip_thickness_mm", "protrusion_mm", "aperture_mm", "width_mm",
         "jaw_drop_mm")
DESCRIPTION = {
    "eyelid": "FLAME eyelid value, mean of both eyes; higher is more closed",
    "brow_mm": "brows (19/20/23/24) above the eye corners (36/39/42/45)",
    "brow_pitch_corrected_mm": "brow_mm minus the track's linear fit on head pitch, centred on the median pitch",
    "forehead_wrinkle": "mean |Gy| / mean |Gx| in a patch above the brows; horizontal wrinkles raise it",
    "corner_lift_mm": "mouth corners (48/54) relative to the nose base (33); up is positive",
    "upper_lip_mm": "nose base (33) to the top of the upper lip (51); an upper-lip raise shortens it",
    "lip_thickness_mm": "upper (51-62) plus lower (66-57) vermilion height; pressing the lips thins them",
    "protrusion_mm": "lip centres (51/57) in front of the mouth corners (48/54)",
    "aperture_mm": "mean inner-lip distance (61-67, 62-66, 63-65)",
    "width_mm": "mouth corner distance (48-54)",
    "jaw_drop_mm": "nose tip (30) above the chin (8)",
}
MAX_LAG_S, LAG_STEP_S = 0.2, 0.02  # as in articulation compare
RIGID = [27, 28, 29, 30, 36, 39, 42, 45]  # nose bridge and eye corners: aligns frames without the brows
PATCH = (0.45, 0.45, 0.08)  # forehead patch half-width, top and bottom above the brows, in inter-ocular distances


def distance(lmk, a, b):
    return np.linalg.norm(lmk[:, a] - lmk[:, b], axis=-1)


def measures(lmk):
    """Region measures in mm from (N, 68, 3) landmarks in mm (FLAME axes: y up, z forward)."""
    return {
        "brow_mm": lmk[:, BROW, 1].mean(1) - lmk[:, EYE_CORNERS, 1].mean(1),
        "corner_lift_mm": lmk[:, [48, 54], 1].mean(1) - lmk[:, 33, 1],
        "upper_lip_mm": lmk[:, 33, 1] - lmk[:, 51, 1],
        "lip_thickness_mm": distance(lmk, 51, 62) + distance(lmk, 66, 57),
        "protrusion_mm": lmk[:, [51, 57], 2].mean(1) - lmk[:, [48, 54], 2].mean(1),
        "aperture_mm": (distance(lmk, 61, 67) + distance(lmk, 62, 66) + distance(lmk, 63, 65)) / 3,
        "width_mm": distance(lmk, 48, 54),
        "jaw_drop_mm": lmk[:, 30, 1] - lmk[:, 8, 1],
    }


def pitch_fit(brow, pitch):
    """Linear brow-on-pitch fit; the corrected brow keeps the track's level at its median pitch."""
    slope, _ = np.polyfit(pitch, brow, 1)
    return brow - slope * (pitch - np.median(pitch)), {"slope_mm_per_deg": round(float(slope), 4),
                                                       "r": round(pearson(pitch, brow), 3)}


def articulation_fit(pred, start, fps, t, y):
    """Best lag within ±MAX_LAG_S, then y ≈ offset + gain · prediction (as in articulation compare)."""
    lags = np.round(np.arange(-MAX_LAG_S, MAX_LAG_S + 1e-9, LAG_STEP_S), 3)
    by_lag = {float(lag): pearson(at(pred, start, fps, t + lag), y) for lag in lags}
    lag = max(by_lag, key=lambda k: by_lag[k] if np.isfinite(by_lag[k]) else -2)
    x = at(pred, start, fps, t + lag)
    ok = np.isfinite(x)
    gain, offset = np.polyfit(x[ok], y[ok], 1)
    return {"lag_s": lag, "r": round(by_lag[lag], 3), "gain": round(float(gain), 3),
            "offset_mm": round(float(offset), 3), "frames": len(y)}


def predicted(fit, pred, start, fps, t):
    return fit["offset_mm"] + fit["gain"] * at(pred, start, fps, t + fit["lag_s"])


# ---------- forehead wrinkles (pixels) ----------

def iod(points):
    return float(np.linalg.norm(points[36:42].mean(0) - points[42:48].mean(0)))


def frame_landmarks(parquet, track_id):
    """{global frame index: (68, 2) image points} for the track's valid static Stage05.4 rows."""
    cols = ["global_frame_index", "landmarks_2d_valid", *[f"{a}_{i}" for a in "xy" for i in range(68)]]
    rows = pq.read_table(parquet, columns=cols, filters=[("track_id", "=", track_id),
                                                        ("extraction_mode", "=", "static")]).to_pylist()
    return {r["global_frame_index"]: np.array([[r[f"x_{i}"], r[f"y_{i}"]] for i in range(68)], np.float32)
            for r in rows if r["landmarks_2d_valid"]}


def crop(points, width, height):
    """Even-sized box around all landmarks, widened upwards to hold the forehead."""
    allp = np.concatenate(list(points))
    d = float(np.median([iod(p) for p in points]))
    lo, hi = allp.min(0), allp.max(0)
    x0, y0 = int(max(0, lo[0] - 0.6 * d)) // 2 * 2, int(max(0, lo[1] - 0.9 * d)) // 2 * 2
    x1, y1 = min(width, hi[0] + 0.6 * d), min(height, hi[1] + 0.3 * d)
    return x0, y0, int(x1 - x0) // 2 * 2, int(y1 - y0) // 2 * 2


def decode_gray(video, times, box):
    """Gray crops at the given movie timestamps (exact PTS); None where no frame matches."""
    x, y, w, h = box
    a, b = min(times), max(times)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", "-ss", f"{max(0., a - 1):.6f}", "-copyts",
           "-noautorotate", "-i", str(video), "-map", "0:v:0", "-an", "-sn",
           "-vf", (f"trim=start={a - PTS_TOLERANCE_S:.6f}:end={b + PTS_TOLERANCE_S:.6f},crop={w}:{h}:{x}:{y},"
                   "format=gray,settb=AVTB,showinfo"),
           "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    run = subprocess.run(cmd, capture_output=True, check=True)
    pts = np.array([int(n) / 1e6 for n in re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", run.stderr)])
    images = np.frombuffer(run.stdout, dtype=np.uint8).reshape(-1, h, w)
    if len(pts) != len(images):
        raise ValueError("PTS and decoded frame counts differ")
    out = []
    for t in times:
        k = int(np.argmin(np.abs(pts - t)))
        out.append(images[k] if abs(pts[k] - t) <= PTS_TOLERANCE_S else None)
    return out


def forehead_patch(ref, d):
    """(x0, y0, x1, y1) above the brows of the reference landmarks."""
    cx, brow_y = ref[[19, 24], 0].mean(), ref[17:27, 1].min()
    half, top, bottom = PATCH
    return int(cx - half * d), int(brow_y - top * d), int(cx + half * d), int(brow_y - bottom * d)


def anisotropy(gray):
    g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    gy, gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
    return float(gy.mean() / max(gx.mean(), 1e-6))


def wrinkles(video, size, parquet, track_id, frames, qc_path):
    """Forehead anisotropy per FLAME frame of the track, on frames aligned to the track's middle frame."""
    points = frame_landmarks(parquet, track_id)
    keyed = [points.get(f["global_frame_index"]) for f in frames]
    valid = [p for p in keyed if p is not None]
    if len(valid) < 3:
        return [None] * len(frames), {"status": "too few landmark frames"}
    box = crop(valid, *size)
    shift = np.array(box[:2], np.float32)
    ref = valid[len(valid) // 2] - shift
    d = float(np.median([iod(p) for p in valid]))
    patch = forehead_patch(ref, d)
    if patch[1] < 0 or patch[0] < 0 or patch[2] > box[2]:
        return [None] * len(frames), {"status": "forehead patch outside the frame", "patch_px": patch}
    images = decode_gray(video, [f["movie_timestamp_sec"] for f in frames], box)
    values, qc = [], None
    for p, image in zip(keyed, images, strict=True):
        if p is None or image is None:
            values.append(None)
            continue
        m, _ = cv2.estimateAffinePartial2D(p[RIGID] - shift, ref[RIGID], method=cv2.LMEDS)
        warped = cv2.warpAffine(image, m, (box[2], box[3]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        values.append(anisotropy(warped[patch[1]:patch[3], patch[0]:patch[2]]))
        qc = warped if qc is None else qc
    if qc is not None:
        qc = cv2.cvtColor(qc, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(qc, patch[:2], patch[2:], (48, 114, 244), 2)
        cv2.imwrite(str(qc_path), qc)
    return values, {"status": "measured", "iod_px": round(d, 1), "crop_xywh": list(box), "patch_px": list(patch),
                    "frames_measured": sum(v is not None for v in values)}


# ---------- run ----------

def landmarks_for(args, rows, prediction, staged):
    """Fitted and predicted landmarks from the runner in the external env."""
    inputs = staged / "runner_inputs.npz"
    sets = {"exp_fits": np.array([[r[f"exp_{k:03d}"] for k in range(100)] for r in rows], np.float32),
            "jaw6d_fits": np.array([[r[f"jaw_{k:03d}"] for k in range(6)] for r in rows], np.float32)}
    for s in prediction["styles"]:
        motion = prediction[f"motion_{s}"]
        sets[f"exp_{s}"], sets[f"jaw_{s}"] = motion[:, :100].astype(np.float32), motion[:, 103:106].astype(np.float32)
    np.savez(inputs, **sets)
    out = staged / "runner_landmarks.npz"
    script = (f"cd {args.artalk} && python {RUNNER} --inputs {inputs.resolve()} "
              f"--embedding {(args.pixel3dmm / EMBEDDING).resolve()} --out {out.resolve()}")
    with (staged / "runner.log").open("x") as log:
        done = subprocess.run(env_command(args, script), stdout=log, stderr=subprocess.STDOUT, check=False)
    if done.returncode:
        kept = args.output_dir.parent / f"{args.output_dir.name}.failed.log"
        shutil.copy(staged / "runner.log", kept)
        raise RuntimeError(f"landmark runner failed, see {kept}")
    data = np.load(out)
    lmk = {k[4:]: data[k] for k in data.files}
    inputs.unlink()
    out.unlink()
    return lmk


def build(args, staged):
    flame_meta = read(args.flame / "flame_tracks.json")
    flame_path = args.flame / "flame_frames.parquet"
    rows = pq.read_table(flame_path).to_pylist()
    meta = read(args.articulation_run / "predict.json")
    prediction = np.load(args.articulation_run / "artalk.npz")
    fps, start = float(prediction["fps"]), meta["audio_start_s"]
    lmk = landmarks_for(args, rows, prediction, staged)
    fitted = measures(lmk["fits"])
    styles = [str(s) for s in prediction["styles"]]
    model = {m: np.mean([measures(lmk[s])[m] for s in styles], axis=0) for m in LOWER}
    t = np.array([r["movie_timestamp_sec"] for r in rows])
    who = [r["character"].upper() for r in rows]
    speech = own_speech(read(args.alignment))
    speaking = np.array([inside(x, speech.get(w, [])) for x, w in zip(t, who, strict=True)])
    pitch = np.array([r["head_pitch_deg"] for r in rows])
    track = np.array([r["track_id"] for r in rows])
    columns = {"eyelid": np.array([(r["eyelids_000"] + r["eyelids_001"]) / 2 for r in rows]), **fitted,
               "brow_pitch_corrected_mm": np.full(len(rows), np.nan), "forehead_wrinkle": [None] * len(rows)}
    video = Path(args.video or flame_meta["video"]["path"])
    timeline = read(Path(args.timeline or flame_meta["sources"]["timeline"]))
    size = video_size(video)
    (staged / "patches").mkdir()
    tracks = {}
    for tid in sorted(set(track)):
        idx = np.flatnonzero(track == tid)
        corrected, fit = pitch_fit(fitted["brow_mm"][idx], pitch[idx])
        columns["brow_pitch_corrected_mm"][idx] = corrected
        frames = [rows[i] for i in idx]
        _, parquet = track_source(timeline, tid)
        values, info = wrinkles(video, size, parquet, tid, frames, staged / "patches" / f"{tid}.png")
        for i, v in zip(idx, values, strict=True):
            columns["forehead_wrinkle"][i] = v
        tracks[tid] = {"shot_id": rows[idx[0]]["shot_id"], "character": rows[idx[0]]["character"],
                       "frames": len(idx), "own_speech_frames": int(speaking[idx].sum()),
                       "brow_pitch_fit": fit, "forehead_wrinkle": info}
    fits = defaultdict(dict)
    residual = {m: np.full(len(rows), np.nan) for m in LOWER}
    expected = {m: np.full(len(rows), np.nan) for m in LOWER}
    for actor in sorted({w for w, s in zip(who, speaking, strict=True) if s}):
        mask = speaking & np.array([w == actor for w in who])
        for m in LOWER:
            fit = articulation_fit(model[m], start, fps, t[mask], fitted[m][mask])
            fits[actor][m] = fit
            expected[m][mask] = predicted(fit, model[m], start, fps, t[mask])
            residual[m][mask] = fitted[m][mask] - expected[m][mask]
    out = []
    for i, r in enumerate(rows):
        row = {k: r[k] for k in ("track_id", "shot_id", "character", "frame_index", "global_frame_index",
                                 "movie_timestamp_sec", "head_pitch_deg", "head_yaw_deg", "head_roll_deg")}
        row["own_speech"] = bool(speaking[i])
        for name, values in columns.items():
            v = values[i]
            row[name] = None if v is None else float(v)
        for m in LOWER:
            row[f"{m}_articulation"] = None if np.isnan(expected[m][i]) else float(expected[m][i])
            row[f"{m}_residual"] = None if np.isnan(residual[m][i]) else float(residual[m][i])
        out.append(row)
    return out, {
        "schema_version": VERSION, "movie_id": flame_meta["movie_id"], "sequence_id": flame_meta["sequence_id"],
        "human_verified": False, "measures": DESCRIPTION, "frames": len(out),
        "parameters": {"brow_landmarks": BROW, "eye_corner_landmarks": EYE_CORNERS, "rigid_landmarks": RIGID,
                       "forehead_patch_iod": dict(zip(("half_width", "top", "bottom"), PATCH, strict=True)),
                       "max_lag_s": MAX_LAG_S, "lag_step_s": LAG_STEP_S, "styles": styles,
                       "speech": "MFA word spans of the visible character"},
        "tracks": tracks, "articulation_fits": fits,
        "sources": {"flame": {"file": str(flame_path), "sha256": sha256_file(flame_path)},
                    "articulation_run": {"file": str(args.articulation_run / "artalk.npz"),
                                         "sha256": sha256_file(args.articulation_run / "artalk.npz")},
                    "alignment": {"file": str(args.alignment), "sha256": sha256_file(args.alignment)},
                    "video": str(video)}}


def readme(report):
    lines = [f"# {report['sequence_id']} · face regions ({VERSION})", "",
             "Machine measurement, not reviewed. Method: `docs/stage07_prototype.md`.", "",
             "| Track | Character | Frames | Own speech | Brow ~ pitch (mm/°, r) | Wrinkle patch |",
             "| --- | --- | --- | --- | --- | --- |"]
    for tid, e in report["tracks"].items():
        w = e["forehead_wrinkle"]
        patch = f"{w['frames_measured']} frames, IOD {w['iod_px']} px" if w["status"] == "measured" else w["status"]
        lines.append(f"| {tid} | {e['character']} | {e['frames']} | {e['own_speech_frames']} | "
                     f"{e['brow_pitch_fit']['slope_mm_per_deg']} ({e['brow_pitch_fit']['r']}) | {patch} |")
    lines += ["", "Generic articulation fits (own speech):", "", "| Actor | Measure | Frames | r (lag) | Gain |",
              "| --- | --- | --- | --- | --- |"]
    for actor, fits in report["articulation_fits"].items():
        for m, f in fits.items():
            lines.append(f"| {actor} | {m} | {f['frames']} | {f['r']} ({f['lag_s']:+.2f} s) | {f['gain']} |")
    lines += ["", ("`patches/` shows each track's aligned reference frame with the forehead patch; it holds film "
                   "frames and stays in `reports/`."), ""]
    return "\n".join(lines)


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        rows, report = build(args, staged)
        pq.write_table(pa.Table.from_pylist(rows), staged / "regions_frames.parquet")
        write_json(staged / "regions.json", report)
        (staged / "README.md").write_text(readme(report), encoding="utf-8")
        for script in (RUNNER, RUNNER.with_name("artalk_runner.py")):
            shutil.copy(script, staged / script.name)
        staged.rename(output)
    print(json.dumps({tid: e["forehead_wrinkle"]["status"] for tid, e in report["tracks"].items()}))


def main():
    home = Path.home()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--flame", required=True, type=Path, help="Stage05 FLAME run")
    parser.add_argument("--articulation-run", required=True, type=Path, help="articulation predict output")
    parser.add_argument("--alignment", required=True, type=Path, help="Stage05 audio alignment.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--video", type=Path, help="default: the video recorded in flame_tracks.json")
    parser.add_argument("--timeline", type=Path, help="Stage06.2 sequence_gaze_timeline.json; default: the FLAME run's")
    parser.add_argument("--artalk", type=Path, default=home / "tools/artalk")
    parser.add_argument("--pixel3dmm", type=Path, default=home / "tools/pixel3dmm")
    parser.add_argument("--conda", type=Path, default=Path(shutil.which("conda") or home / "miniforge3/bin/conda"))
    parser.add_argument("--env", default="artalk")
    parser.add_argument("--memory-max", default="8G")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
