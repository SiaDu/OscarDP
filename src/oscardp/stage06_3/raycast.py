"""Stage06.3 raycast · gaze targets by casting each frame's 3D gaze ray into the Stage06.1 scene3d.

Every frame with gaze (Stage06.2 gaze3d) is turned into the scene frame with its shot's camera (nearest key frame).
The ray starts at the looker's head in the scene (else at the PnP face centre). Candidate targets are every other
located character's head and, when the scene has a table, TABLE: the looker's own plate. Other people's plates
and the table centre are left out: seen from across the table they lie about 10° below a face, closer than the gaze
error, so the person wins. The target is the
candidate with the smallest angle to the ray if that angle is at most ACCEPT_DEG (PRIOR_ACCEPT_DEG for cameras placed
by the reverse-shot prior, whose yaw is uncertain by about PRIOR_YAW_DEG); otherwise AWAY, with a direction
in the looker's own frame (forward = toward the other people, or the table centre): DOWN / UP beyond VERTICAL_DEG
of elevation, else LEFT / RIGHT. There is no partner: every character is judged the same way.

Per-frame labels are smoothed with a running mode over SMOOTH frames and cut into segments; frames without gaze
leave gaps. With `--refine`, each shot and looker gets one constant angular offset (median residual of frames
already within ACCEPT_DEG of a target, at least REFINE_MIN frames, at most REFINE_MAX_DEG), and frames are
labelled again: this absorbs a per-shot camera or per-person gaze bias. With `--grid`, only cameras whose yaw is a
prior (scene3d placement "prior" or "unverified") get an offset: the azimuth and elevation shift within ±GRID_DEG that
puts the most frames near some target, all targets at once, with a quadratic prior toward no shift.
"""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.face_boxes import FPS
from oscardp.stage06_2.inputs import read

VERSION = "stage06.3.raycast.v1"
ACCEPT_DEG = 20.0
VERTICAL_DEG = 20.0
SMOOTH = 5
MAX_GAP_FRAMES = 2
REFINE_MIN = 15
REFINE_MAX_DEG = 20.0
GRID_DEG = 25.0  # --grid: offsets searched within ±GRID_DEG
GRID_STEP_DEG = 2.5
GRID_TAU_DEG = 12.0
GRID_PRIOR, GRID_PRIOR_DEG = 0.1, 15.0
PRIOR_YAW_DEG = 20.0  # typical offset of a single's camera from the eyeline it stands for
PRIOR_ACCEPT_DEG = math.hypot(ACCEPT_DEG, PRIOR_YAW_DEG)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def angle(a, b):
    return math.degrees(math.acos(max(-1., min(1., float(unit(a) @ unit(b))))))


class Scene:
    def __init__(self, scene):
        self.units = scene["units_per_metre"]
        self.up = unit(scene["up"])
        self.heads = {k: np.array(p["head"]) for k, p in scene["people"].items()}
        self.table = scene["table"]
        self.plates = {k: np.array(p) for k, p in scene["plates"].items()}
        self.keyframes = {sid: sorted(s["keyframes"], key=lambda k: k["frame_index"]) for sid, s in scene["shots"].items()}
        self.placement = {sid: s.get("placement") for sid, s in scene["shots"].items()}

    def yaw_unknown(self, shot_id):
        """True for cameras placed by the reverse-shot prior (or unchecked); scene3d v1 has no placements."""
        return self.placement.get(shot_id) in (None, "prior", "unverified")

    def camera(self, shot_id, frame):
        k = min(self.keyframes[shot_id], key=lambda k: abs(k["frame_index"] - frame))
        return np.array(k["R"]), np.array(k["t"])

    def targets(self, looker):
        out = {k: h for k, h in self.heads.items() if k != looker}
        if self.table and looker in self.plates:
            out["TABLE#0"] = self.plates[looker]
        return out

    def forward(self, looker, origin):
        ahead = [h for k, h in self.heads.items() if k != looker]
        aim = np.array(self.table["centre"]) if self.table else (np.mean(ahead, axis=0) if ahead else None)
        if aim is None:
            return None
        f = aim - origin
        f = f - (f @ self.up) * self.up
        return unit(f) if np.linalg.norm(f) > 1e-9 else None


def label_ray(scene, looker, origin, d, accept=ACCEPT_DEG):
    """(label, best angle, margin to the next different target)."""
    targets = scene.targets(looker)
    scored = sorted(((angle(d, p - origin), k.split("#")[0]) for k, p in targets.items()), key=lambda x: x[0])
    best_angle, best = scored[0] if scored else (180., None)
    other = next((a for a, k in scored if k != best), 180.)
    if best is not None and best_angle <= accept:
        return best, best_angle, other - best_angle
    elevation = math.degrees(math.asin(max(-1., min(1., float(d @ scene.up)))))
    if elevation < -VERTICAL_DEG:
        return "AWAY:DOWN", best_angle, None
    if elevation > VERTICAL_DEG:
        return "AWAY:UP", best_angle, None
    f = scene.forward(looker, origin)
    if f is None:
        return "AWAY:SIDE", best_angle, None
    right = np.cross(f, scene.up)
    return ("AWAY:RIGHT" if d @ right > 0 else "AWAY:LEFT"), best_angle, None


def spherical(scene, d, e1, e2):
    return math.atan2(d @ e2, d @ e1), math.asin(max(-1., min(1., float(d @ scene.up))))


def from_spherical(scene, az, el, e1, e2):
    return math.cos(el) * (math.cos(az) * e1 + math.sin(az) * e2) + math.sin(el) * scene.up


def frame_rays(scene, rows):
    out = []
    for r in rows:
        if not r["ok"] or r["shot_id"] not in scene.keyframes:
            continue
        R, t = scene.camera(r["shot_id"], r["frame_index"])
        d = unit(R.T @ np.array([r["gaze_x"], r["gaze_y"], r["gaze_z"]]))
        if r["character"] in scene.heads:
            origin = scene.heads[r["character"]]
        else:
            face = np.array([r["face_x"], r["face_y"], r["face_z"]]) / 1000. * scene.units
            origin = R.T @ (face - t)
        accept = PRIOR_ACCEPT_DEG if scene.yaw_unknown(r["shot_id"]) else ACCEPT_DEG
        out.append({**r, "d": d, "origin": origin, "accept": accept})
    return out


def grid_offset(scene, members, e1, e2):
    """(azimuth, elevation) offset in radians that best puts all frames of one shot and looker on some target.

    Score: soft count of frames within GRID_TAU_DEG of their nearest target, minus a quadratic prior on the offset
    (GRID_PRIOR share of the frames at GRID_PRIOR_DEG). The whole target pattern is matched at once.
    """
    targets = list(scene.targets(members[0]["character"]).values())
    D = np.array([r["d"] for r in members])
    O = np.array([r["origin"] for r in members])
    T = np.stack([np.array(p)[None, :] - O for p in targets], axis=1)
    T /= np.linalg.norm(T, axis=2, keepdims=True)
    az, el = np.arctan2(D @ e2, D @ e1), np.arcsin(np.clip(D @ scene.up, -1, 1))
    steps = np.radians(np.arange(-GRID_DEG, GRID_DEG + 1e-9, GRID_STEP_DEG))
    best = (-np.inf, 0., 0.)
    for daz in steps:
        for delv in steps:
            e = np.clip(el + delv, -np.pi / 2, np.pi / 2)
            d2 = (np.cos(e)[:, None] * (np.cos(az + daz)[:, None] * e1 + np.sin(az + daz)[:, None] * e2)
                  + np.sin(e)[:, None] * scene.up)
            ang = np.degrees(np.arccos(np.clip(np.einsum("fc,fkc->fk", d2, T).max(axis=1), -1, 1)))
            score = np.clip(1 - (ang / GRID_TAU_DEG) ** 2, 0, None).sum()
            score -= len(D) * GRID_PRIOR * (math.degrees(daz) ** 2 + math.degrees(delv) ** 2) / GRID_PRIOR_DEG ** 2
            if score > best[0]:
                best = (score, float(daz), float(delv))
    return best[1], best[2]


def label_all(scene, rays, refine, grid=False):
    e1 = unit(np.cross(scene.up, [1., 0., 0.]) if abs(scene.up[0]) < 0.9 else np.cross(scene.up, [0., 1., 0.]))
    e2 = np.cross(scene.up, e1)
    offsets = {}
    for r in rays:
        r["label"], r["angle"], r["margin"] = label_ray(scene, r["character"], r["origin"], r["d"], r["accept"])
    if grid:
        groups = defaultdict(list)
        for r in rays:
            groups[r["shot_id"], r["character"]].append(r)
        for key, members in groups.items():
            if len(members) < REFINE_MIN or not scene.targets(key[1]) or not scene.yaw_unknown(key[0]):
                continue
            daz, delv = grid_offset(scene, members, e1, e2)
            offsets["|".join(key)] = {"azimuth_deg": round(math.degrees(daz), 2),
                                      "elevation_deg": round(math.degrees(delv), 2), "frames": len(members)}
            for r in members:
                az, el = spherical(scene, r["d"], e1, e2)
                r["d"] = unit(from_spherical(scene, az + daz, max(-math.pi / 2, min(math.pi / 2, el + delv)), e1, e2))
                r["label"], r["angle"], r["margin"] = label_ray(scene, r["character"], r["origin"], r["d"], r["accept"])
        return offsets
    if refine:
        groups = defaultdict(list)
        for r in rays:
            groups[r["shot_id"], r["character"]].append(r)
        for key, members in groups.items():
            res = []
            targets = scene.targets(key[1])
            for r in members:
                if r["label"].startswith("AWAY"):
                    continue
                name = r["label"]
                pts = [p for k, p in targets.items() if k.split("#")[0] == name]
                p = min(pts, key=lambda p: angle(r["d"], p - r["origin"]))
                az_t, el_t = spherical(scene, unit(p - r["origin"]), e1, e2)
                az_g, el_g = spherical(scene, r["d"], e1, e2)
                res.append(((az_t - az_g + math.pi) % (2 * math.pi) - math.pi, el_t - el_g))
            if len(res) < REFINE_MIN:
                continue
            daz, delv = float(np.median([a for a, _ in res])), float(np.median([b for _, b in res]))
            cap = math.radians(REFINE_MAX_DEG)
            daz, delv = max(-cap, min(cap, daz)), max(-cap, min(cap, delv))
            offsets["|".join(key)] = {"azimuth_deg": round(math.degrees(daz), 2),
                                      "elevation_deg": round(math.degrees(delv), 2), "frames": len(res)}
            for r in members:
                az, el = spherical(scene, r["d"], e1, e2)
                r["d"] = unit(from_spherical(scene, az + daz, max(-math.pi / 2, min(math.pi / 2, el + delv)), e1, e2))
                r["label"], r["angle"], r["margin"] = label_ray(scene, r["character"], r["origin"], r["d"], r["accept"])
    return offsets


def smooth(labels, window):
    half = window // 2
    out = []
    for i in range(len(labels)):
        near = labels[max(0, i - half):i + half + 1]
        counts = Counter(near)
        top = max(counts.values())
        out.append(labels[i] if counts[labels[i]] == top else next(x for x in near if counts[x] == top))
    return out


def segments_of(frames):
    """frames: rays of one track in frame order → runs of equal smoothed labels, split at gaps."""
    runs, block = [], []
    for r in frames:
        if block and r["frame_index"] - block[-1]["frame_index"] > MAX_GAP_FRAMES + 1:
            runs.append(block)
            block = []
        block.append(r)
    if block:
        runs.append(block)
    segments = []
    for block in runs:
        labels = smooth([r["label"] for r in block], SMOOTH)
        start = 0
        for i in range(1, len(block) + 1):
            if i < len(block) and labels[i] == labels[start]:
                continue
            part = block[start:i]
            target, _, direction = labels[start].partition(":")
            segments.append({"kind": "HOLD", "target": target, "direction": direction or None,
                             "start_s": part[0]["frame_index"] / FPS, "end_s": (part[-1]["frame_index"] + 1) / FPS,
                             "frames": len(part), "median_angle_deg": round(float(np.median([r["angle"] for r in part])), 2),
                             "track_id": part[0]["track_id"]})
            start = i
    return segments


def build(scene, rows, refine, grid=False):
    rays = frame_rays(scene, rows)
    offsets = label_all(scene, rays, refine, grid)
    by_track = defaultdict(list)
    for r in rays:
        by_track[r["shot_id"], r["track_id"], r["character"]].append(r)
    lookers = defaultdict(lambda: {"tracks": [], "segments": []})
    for (sid, tid, character), members in sorted(by_track.items()):
        members.sort(key=lambda r: r["frame_index"])
        lk = lookers[sid, character]
        lk["tracks"].append(tid)
        lk["segments"] += segments_of(members)
    out = []
    for (sid, character), lk in sorted(lookers.items()):
        segs = sorted(lk["segments"], key=lambda s: s["start_s"])
        for n, s in enumerate(segs, 1):
            s["segment_id"] = f"{sid}_{character.lower()}_r{n:03d}"
        out.append({"shot_id": sid, "character": character, "tracks": lk["tracks"], "segments": segs})
    return out, rays, offsets


def readme(doc):
    lines = [f"# {doc['sequence_id']} · Stage06.3 raycast ({VERSION})", "",
             "Machine targets from 3D gaze rays in the scene3d geometry; not reviewed. "
             f"Accept ≤ {ACCEPT_DEG}°, vertical {VERTICAL_DEG}°, smoothing {SMOOTH} frames, refine {doc['refine']}.", "",
             "| Shot | Looker | Segments | Seconds by target |", "| --- | --- | --- | --- |"]
    for lk in doc["lookers"]:
        secs = Counter()
        for s in lk["segments"]:
            secs[s["target"] + (f" {s['direction']}" if s["direction"] else "")] += s["end_s"] - s["start_s"]
        lines.append(f"| {lk['shot_id']} | {lk['character']} | {len(lk['segments'])} | "
                     + ", ".join(f"{k} {v:.1f}" for k, v in secs.most_common()) + " |")
    if doc["offsets"]:
        lines += ["", "Refine offsets (°): " + "; ".join(f"{k} az {v['azimuth_deg']} el {v['elevation_deg']}"
                                                      for k, v in doc["offsets"].items())]
    return "\n".join(lines) + "\n"


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    scene_path, gaze_path = args.scene3d / "scene3d.json", args.gaze / "gaze_frames.parquet"
    scene_doc = read(scene_path)
    scene = Scene(scene_doc["scene"])
    rows = pq.read_table(gaze_path).to_pylist()
    lookers, rays, offsets = build(scene, rows, args.refine, args.grid)
    doc = {"schema_version": VERSION, "movie_id": scene_doc["movie_id"], "sequence_id": scene_doc["sequence_id"],
           "human_verified": False, "refine": "grid" if args.grid else "median" if args.refine else None,
           "method": {"accept_deg": ACCEPT_DEG, "vertical_deg": VERTICAL_DEG, "smooth_frames": SMOOTH,
                      "max_gap_frames": MAX_GAP_FRAMES, "refine_min": REFINE_MIN, "refine_max_deg": REFINE_MAX_DEG,
                      "grid_deg": GRID_DEG, "grid_step_deg": GRID_STEP_DEG, "grid_tau_deg": GRID_TAU_DEG,
                      "grid_prior": GRID_PRIOR, "grid_prior_deg": GRID_PRIOR_DEG,
                      "prior_yaw_deg": PRIOR_YAW_DEG, "prior_accept_deg": round(PRIOR_ACCEPT_DEG, 2),
                      "targets": "other located heads; TABLE = the looker's own plate when the scene has a table",
                      "grid_shots": "cameras placed by the reverse-shot prior or unchecked"},
           "sources": {"scene3d": {"file": str(scene_path), "sha256": sha256_file(scene_path)},
                       "gaze3d": {"file": str(gaze_path), "sha256": sha256_file(gaze_path)}},
           "offsets": offsets, "lookers": lookers}
    frames = pa.Table.from_pylist([{"shot_id": r["shot_id"], "track_id": r["track_id"], "character": r["character"],
                                    "frame_index": r["frame_index"], "t": r["frame_index"] / FPS, "label": r["label"],
                                    "angle_deg": r["angle"], "margin_deg": r["margin"],
                                    "dx": float(r["d"][0]), "dy": float(r["d"][1]), "dz": float(r["d"][2])}
                                   for r in rays])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        write_json(staged / "gaze_targets.json", doc)
        pq.write_table(frames, staged / "raycast_frames.parquet")
        (staged / "README.md").write_text(readme(doc), encoding="utf-8")
        staged.rename(output)
    print(f"{len(lookers)} lookers, {len(rays)} frames → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene3d", required=True, type=Path, help="Stage06.1 scene3d run")
    parser.add_argument("--gaze", required=True, type=Path, help="Stage06.2 gaze3d run")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--refine", action="store_true", help="one angular offset per shot and looker (median)")
    parser.add_argument("--grid", action="store_true",
                        help="for cameras placed by the reverse-shot prior: one offset per shot and looker that best "
                             "fits all targets")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
