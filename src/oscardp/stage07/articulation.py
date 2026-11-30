"""Stage07 generic articulation: how much of the measured mouth motion does a speech-driven model predict?

`predict` exports Pixel3DMM expression and jaw per frame, runs ARTalk on the sequence audio in its own conda env
(`artalk_runner.py`, under a memory cap) and stores both as mouth geometry (mm, mean shape, no head rotation).
`compare` keeps frames where the visible character is the one speaking (MFA word spans) and reports, per measure,
the correlation of measured with predicted mouth geometry at the best lag within ±MAX_LAG_S, a per-actor linear
fit (offset and gain = speaking style) and the residual left for acting. Predictions are averaged over styles.
"""

import argparse
import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.inputs import read

VERSION = "stage07.articulation.v1"
MEASURES = ("aperture_mm", "width_mm", "protrusion_mm", "jaw_drop_mm")
STYLES = ("default", *(f"natural_{k}" for k in range(8)))
MAX_LAG_S = 0.2
LAG_STEP_S = 0.02
MIN_FRAMES = 30  # own-speech frames needed for a per-shot correlation
CONTROL_SHIFTS_S = (-5., -4., -3., 3., 4., 5.)  # prediction moved off the speech: what correlation remains by chance
RUNNER = Path(__file__).with_name("artalk_runner.py")
EMBEDDING = "src/pixel3dmm/preprocessing/MICA/data/FLAME2020/landmark_embedding.npy"


def env_command(args, script):
    """Run a bash script in the external conda env, under a memory cap and at low priority."""
    return ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={args.memory_max}",
            "-p", "MemorySwapMax=0", "nice", "-n", "19", str(args.conda), "run", "--no-capture-output",
            "-n", args.env, "bash", "-c", script]


def predict(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    flame_path = args.flame / "flame_frames.parquet"
    cols = ["track_id", "shot_id", "character", "movie_timestamp_sec", *(f"exp_{k:03d}" for k in range(100)),
            *(f"jaw_{k:03d}" for k in range(6))]
    rows = pq.read_table(flame_path, columns=cols).to_pylist()
    audio = read(args.audio_prepare / "audio_prepare.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        fits = staged / "fits.npz"
        np.savez(fits, exp=np.array([[r[f"exp_{k:03d}"] for k in range(100)] for r in rows], np.float32),
                 jaw6d=np.array([[r[f"jaw_{k:03d}"] for k in range(6)] for r in rows], np.float32))
        script = " && ".join([
            f"cd {args.artalk}",
            (f"python {RUNNER} --audio {(args.audio_prepare / 'sequence.wav').resolve()} "
             f"--styles {' '.join(args.styles)} --embedding {(args.pixel3dmm / EMBEDDING).resolve()} "
             f"--fits {fits.resolve()} --repeat 2 --out {(staged / 'artalk.npz').resolve()}")])
        with (staged / "artalk.log").open("x") as log:
            done = subprocess.run(env_command(args, script), stdout=log, stderr=subprocess.STDOUT, check=False)
        if done.returncode:
            kept = output.parent / f"{output.name}.failed.log"
            shutil.copy(staged / "artalk.log", kept)
            raise RuntimeError(f"ARTalk failed, see {kept}")
        fits.unlink()
        index = [{k: r[k] for k in ("track_id", "shot_id", "character", "movie_timestamp_sec")} for r in rows]
        commit = subprocess.run(["git", "-C", str(args.artalk), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        write_json(staged / "predict.json", {
            "schema_version": VERSION, "human_verified": False, "audio_start_s": audio["start"],
            "styles": list(args.styles), "frames_index": index,
            "artalk": {"checkout": str(args.artalk), "commit": commit, "env": args.env},
            "sources": {"flame": {"file": str(flame_path), "sha256": sha256_file(flame_path)},
                        "audio": {"file": str(args.audio_prepare / "sequence.wav"),
                                  "sha256": sha256_file(args.audio_prepare / "sequence.wav")}}})
        shutil.copy(RUNNER, staged / RUNNER.name)
        staged.rename(output)
    print(f"{len(rows)} fitted frames, styles {', '.join(args.styles)} → {output}")


def own_speech(alignment):
    """{speaker: sorted word spans} from the MFA alignment."""
    spans = defaultdict(list)
    for u in alignment["utterances"]:
        spans[u["speaker"].upper()] += [(w["start"], w["end"]) for w in u["words"]]
    return {k: sorted(v) for k, v in spans.items()}


def inside(t, spans):
    lo, hi = 0, len(spans)
    while lo < hi:
        mid = (lo + hi) // 2
        if spans[mid][1] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo < len(spans) and spans[lo][0] <= t


def at(series, start, fps, t):
    """Linear interpolation of a frame series (frame k at start + k / fps) at times t."""
    x = start + np.arange(len(series)) / fps
    return np.interp(t, x, series, left=np.nan, right=np.nan)


def pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else math.nan


def compare(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    meta = read(args.run / "predict.json")
    data = np.load(args.run / "artalk.npz")
    fps, start = float(data["fps"]), meta["audio_start_s"]
    styles = list(meta["styles"])
    predicted = np.mean([data[f"mouth_{s}"] for s in styles], axis=0)  # (T, 4)
    spread = np.std([data[f"mouth_{s}"] for s in styles], axis=0)
    measured = data["mouth_fits"]
    index = meta["frames_index"]
    speech = own_speech(read(args.alignment))
    t = np.array([r["movie_timestamp_sec"] for r in index])
    who = [r["character"].upper() for r in index]
    speaking = np.array([inside(x, speech.get(w, [])) for x, w in zip(t, who, strict=True)])
    lags = np.round(np.arange(-MAX_LAG_S, MAX_LAG_S + 1e-9, LAG_STEP_S), 3)
    report = {"schema_version": VERSION, "human_verified": False, "styles": styles, "frames": len(t),
              "own_speech_frames": int(speaking.sum()),
              "determinism_max_diff": {s: float(data[f"repeat_max_diff_{s}"]) for s in styles
                                       if f"repeat_max_diff_{s}" in data},
              "style_spread_mm": {m: round(float(np.nanmean(spread[:, k])), 3) for k, m in enumerate(MEASURES)},
              "actors": {}}
    rows = []
    for actor in sorted({w for w, s in zip(who, speaking, strict=True) if s}):
        mask = speaking & np.array([w == actor for w in who])
        shots = sorted({index[i]["shot_id"] for i in np.flatnonzero(mask)})
        entry = {"frames": int(mask.sum()), "shots": shots, "measures": {}}
        for k, m in enumerate(MEASURES):
            y = measured[mask, k]
            by_lag = {float(lag): pearson(at(predicted[:, k], start, fps, t[mask] + lag), y) for lag in lags}
            lag = max(by_lag, key=lambda x: by_lag[x] if math.isfinite(by_lag[x]) else -2)
            x = at(predicted[:, k], start, fps, t[mask] + lag)
            ok = np.isfinite(x)
            gain, offset = np.polyfit(x[ok], y[ok], 1)
            resid = y - (offset + gain * x)
            silent = ~speaking & np.array([w == actor for w in who])
            per_shot = {}
            for shot in shots:
                sm = mask & np.array([r["shot_id"] == shot for r in index])
                if sm.sum() >= MIN_FRAMES:
                    per_shot[shot] = round(pearson(at(predicted[:, k], start, fps, t[sm] + lag), measured[sm, k]), 2)
            entry["measures"][m] = {
                "best_lag_s": lag, "r": round(by_lag[lag], 3), "r_at_zero_lag": round(by_lag[0.0], 3),
                "r2": round(by_lag[lag] ** 2, 3), "gain": round(float(gain), 3), "offset_mm": round(float(offset), 3),
                "r_shifted_control": round(float(np.nanmedian(
                    [pearson(at(predicted[:, k], start, fps, t[mask] + lag + c), y) for c in CONTROL_SHIFTS_S])), 3),
                "measured_sd_mm": round(float(np.std(y)), 3), "residual_sd_mm": round(float(np.nanstd(resid)), 3),
                "r_when_not_speaking": round(pearson(at(predicted[:, k], start, fps, t[silent] + lag),
                                                     measured[silent, k]), 3) if silent.sum() > 2 else None,
                "per_shot_r": per_shot}
            for i, value, res in zip(np.flatnonzero(mask), x, resid, strict=True):
                rows.append({"track_id": index[i]["track_id"], "shot_id": index[i]["shot_id"], "character": actor,
                             "movie_timestamp_sec": float(t[i]), "measure": m, "measured_mm": float(measured[i, k]),
                             "predicted_mm": float(value), "residual_mm": float(res)})
        report["actors"][actor] = entry
    report["parameters"] = {"max_lag_s": MAX_LAG_S, "lag_step_s": LAG_STEP_S, "min_frames": MIN_FRAMES,
                            "control_shifts_s": CONTROL_SHIFTS_S,
                            "speech": "MFA word spans of the visible character"}
    report["sources"] = {"run": str(args.run), "alignment": {"file": str(args.alignment),
                                                             "sha256": sha256_file(args.alignment)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        write_json(staged / "articulation.json", report)
        pq.write_table(pa.Table.from_pylist(rows), staged / "articulation_frames.parquet")
        (staged / "README.md").write_text(readme(report), encoding="utf-8")
        staged.rename(output)
    print(json.dumps({a: {m: (v["r"], v["best_lag_s"]) for m, v in e["measures"].items()}
                      for a, e in report["actors"].items()}))


def readme(report):
    lines = [f"# Generic articulation (ARTalk) against Pixel3DMM ({VERSION})", "",
             "Machine evidence, not reviewed. Method: `docs/stage07_prototype.md`.", "",
             (f"Own-speech frames: {report['own_speech_frames']} of {report['frames']}. Styles averaged: "
              f"{', '.join(report['styles'])}."), "",
             "| Actor | Measure | Frames | r (lag) | r, prediction shifted 3–5 s | Gain | Measured SD | Residual SD |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for actor, e in report["actors"].items():
        for m, v in e["measures"].items():
            lines.append(f"| {actor} | {m} | {e['frames']} | {v['r']} ({v['best_lag_s']:+.2f} s) | "
                         f"{v['r_shifted_control']} | {v['gain']} | {v['measured_sd_mm']} | {v['residual_sd_mm']} |")
    return "\n".join([*lines, ""])


def main():
    home = Path.home()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--flame", required=True, type=Path, help="Stage05 FLAME run")
    p.add_argument("--audio-prepare", required=True, type=Path, help="Stage05 audio prepare run (sequence.wav)")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--styles", nargs="+", default=list(STYLES))
    p.add_argument("--artalk", type=Path, default=home / "tools/artalk")
    p.add_argument("--pixel3dmm", type=Path, default=home / "tools/pixel3dmm")
    p.add_argument("--conda", type=Path, default=Path(shutil.which("conda") or home / "miniforge3/bin/conda"))
    p.add_argument("--env", default="artalk")
    p.add_argument("--memory-max", default="10G")
    c = sub.add_parser("compare")
    c.add_argument("--run", required=True, type=Path, help="predict output")
    c.add_argument("--alignment", required=True, type=Path, help="Stage05 audio alignment.json")
    c.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    (predict if args.command == "predict" else compare)(args)


if __name__ == "__main__":
    main()
