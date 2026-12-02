"""Stage06.1 scene3d · a coarse 3D scene for a sequence: one camera per key frame, each character's head, table, plates.

The world is metric and anchored on one shot: the shot whose key frames show the most located characters (at least
two; usually the wide shot). Its first key frame's camera is the world frame (OpenCV axes, metres).

- Registration: every other shot goes through VGGT (`vggt_runner.py`, conda env `vggt`) together with the anchor's
  key frames, one pair at a time. Scale comes from face boxes (FACE_HEIGHT_M). A shot is registered when each
  character it shows lands within REGISTER_TOL_M of where the anchor puts that character ("vggt"). A single (one
  character) whose camera, seen from above at that character's head, is more than BEHIND_DEG from every other
  located head is not registered: the camera sees the face, so it sits behind the subject only when VGGT has
  mirrored it ("side_deg" records the smallest angle).
- Heads: a face box gives a 3D face point (median depth of the inner box), pushed HEAD_DEPTH_M back along the view
  ray. A character the anchor shows only from behind (a person without a face box) is found with Keypoint R-CNN
  (`persons_runner.py`) when exactly one character and one person are left over. A head is the median of the anchor's
  and the registered shots' observations.
- Close-ups (median face box at least CLOSEUP_FACE_SHARE of the frame height) are never placed by VGGT: their
  background is blurred, and a camera mirrored about the subject passes the head check. These and the shots that
  fail the check keep VGGT's tilt and roll, and the camera is turned about the subject's vertical axis onto the line
  from the subject to the person in the reverse shot ("prior": film convention puts a single's camera near that
  person's eyeline; the reverse shot is the nearest shot of another character, ties to the closer shot size). On that
  line the third person's side follows from the layout alone. The subject's distance comes from the face box size.
- Up: mean camera up of the anchor and registered shots, refined by the table plane. Table (only when Stage03 lists
  a table): a RANSAC plane through the anchor's depth below the heads. Each plate lies PLATE_M from its owner's foot
  point toward the table centre.

`--reuse` takes VGGT and person boxes from an earlier run of the same sequence instead of running them again.

The result is machine geometry, not reviewed.
"""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from oscardp.shots.transnet import sha256_file
from oscardp.stage06_2.evidence_replay import write_json
from oscardp.stage06_2.face_boxes import FPS, boxes, shots
from oscardp.stage06_2.inputs import read

VERSION = "stage06.1.scene3d.v3"
FACE_HEIGHT_M = 0.21  # Stage05 face box height (brow to chin), metres
HEAD_DEPTH_M = 0.10  # face surface (or back of the head) to head centre
REGISTER_TOL_M = 0.5
BEHIND_DEG = 90.0  # a single's camera this far round from every other head (top view, at the subject) is behind it
CLOSEUP_FACE_SHARE = 0.45
PLATE_M = 0.30  # head foot point to own plate, toward the table centre
EYE_OVER_TABLE_M = 0.45  # fallback when no table plane is found
TABLE_BAND_M = (0.15, 0.9)  # table searched this far below the mean head height
TABLE_RADIUS_M = 1.6  # and this far from the head centroid, horizontally
RANSAC_TOL_M = 0.025
UP_TOL_DEG = 25.0
PER_FRAME = ("keys", "sets", "extrinsic", "intrinsic", "depth", "depth_conf")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def pick_keyframes(shot_list, faces, per_shot):
    """Frames at evenly spaced points of each shot, moved to the nearest frame with a mapped face if any."""
    by_shot = {}
    for (shot_id, _), entry in faces.items():
        by_shot.setdefault(shot_id, set()).update(f["frame_index"] for f in entry["frames"])
    picked = []
    for shot in shot_list:
        a, b = shot["start_frame"], shot["end_frame"]
        n = per_shot + (1 if shot["end_s"] - shot["start_s"] > 8 else 0)
        targets = [a + (b - a) * (i + 1) / (n + 1) for i in range(n)]
        with_face = sorted(by_shot.get(shot["shot_id"], []))
        chosen = set()
        for x in targets:
            near = [f for f in with_face if abs(f - x) <= (b - a) / (2 * (n + 1))]
            chosen.add(min(near, key=lambda f: abs(f - x)) if near else int(round(x)))
        picked += [{"shot_id": shot["shot_id"], "frame_index": f, "key": f"{shot['shot_id']}_{f}"}
                   for f in sorted(chosen) if a <= f < b]
    return picked


def faces_at(faces, shot_id, frame_index):
    """(character, box) of mapped faces within one frame of a key frame."""
    out = []
    for (sid, _), entry in faces.items():
        if sid != shot_id:
            continue
        near = [f for f in entry["frames"] if abs(f["frame_index"] - frame_index) <= 1]
        if near:
            out.append((entry["character"], min(near, key=lambda f: abs(f["frame_index"] - frame_index))["bbox_xywh"]))
    return out


def choose_anchor(frames, faces):
    """The shot whose key frames show the most located characters (two or more); ties go to more face frames."""
    best = None
    for shot_id in dict.fromkeys(f["shot_id"] for f in frames):
        chars = {c for f in frames if f["shot_id"] == shot_id for c, _ in faces_at(faces, shot_id, f["frame_index"])}
        n = sum(len(e["frames"]) for (sid, _), e in faces.items() if sid == shot_id)
        if len(chars) >= 2 and (best is None or (len(chars), n) > best[0]):
            best = ((len(chars), n), shot_id)
    return best[1] if best else None


def frame_sets(frames, anchor):
    """The anchor alone, then each other shot with the anchor's key frames first."""
    own = [f for f in frames if f["shot_id"] == anchor]
    out = [{**f, "set": anchor} for f in own]
    for shot_id in dict.fromkeys(f["shot_id"] for f in frames):
        if shot_id != anchor:
            out += [{**f, "set": shot_id} for f in own + [g for g in frames if g["shot_id"] == shot_id]]
    return out


def extract(video, frames, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for f in frames:
        path = folder / f"{f['key']}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{(f['frame_index'] + 0.5) / FPS:.4f}", "-i", str(video),
                        "-frames:v", "1", "-q:v", "2", "-y", str(path)], check=True)
        f["path"] = str(path)


def run_env(runner, args, *extra):
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={args.memory}", "-p", "MemorySwapMax=0",
           "nice", "-n", "19", str(args.conda), "run", "--no-capture-output", "-n", args.env, "python",
           str(Path(__file__).with_name(runner).resolve()), *map(str, extra)]
    subprocess.run(cmd, check=True)


def run_vggt(sets, staged, args):
    spec = staged / "vggt_frames.json"
    spec.write_text(json.dumps([{"key": f["key"], "path": f["path"], "set": f["set"]} for f in sets]), encoding="utf-8")
    out = staged / "vggt.npz"
    run_env("vggt_runner.py", args, "--frames", spec, "--output", out, "--model", args.vggt_model)
    return dict(np.load(out))


def run_persons(frames, staged, args):
    spec = staged / "persons_frames.json"
    spec.write_text(json.dumps([{"key": f["key"], "path": f["path"]} for f in frames]), encoding="utf-8")
    out = staged / "persons.json"
    run_env("persons_runner.py", args, "--frames", spec, "--output", out)
    return read_persons(out)


def read_persons(path):
    doc = json.loads(Path(path).read_text())
    return {f["key"]: f["persons"] for f in doc["frames"]}, doc["model"]


def camera_records(npz, frames):
    E, K = npz["extrinsic"], npz["intrinsic"]
    out = []
    for i, f in enumerate(frames):
        R, t = E[i][:, :3].astype(float), E[i][:, 3].astype(float)
        out.append({**f, "index": i, "R": R, "t": t, "K": K[i].astype(float), "center": -R.T @ t,
                    "up": -R.T @ np.array([0., 1., 0.]), "forward": R.T @ np.array([0., 0., 1.])})
    return out


def sample_depth(npz, cam, u, v, half_w, half_h):
    """Median depth (confident half) of a full-frame pixel window, at the model resolution."""
    w0, h0 = npz["original_size"]
    w1, h1 = npz["model_size"]
    sx, sy = w1 / w0, h1 / h0
    u0, u1 = int((u - half_w) * sx), int(math.ceil((u + half_w) * sx))
    v0, v1 = int((v - half_h) * sy), int(math.ceil((v + half_h) * sy))
    d = npz["depth"][cam["index"], max(0, v0):v1 + 1, max(0, u0):u1 + 1]
    c = npz["depth_conf"][cam["index"], max(0, v0):v1 + 1, max(0, u0):u1 + 1]
    return float(np.median(d[c >= np.median(c)])) if d.size else None


def face_points(npz, cams, faces):
    """One 3D face observation per mapped face box in a key frame (VGGT units), with its box-size camera point."""
    obs = []
    for cam in cams:
        for character, (x, y, w, h) in faces_at(faces, cam["shot_id"], cam["frame_index"]):
            cx, cy = x + w / 2, y + h / 2
            depth = sample_depth(npz, cam, cx, cy, 0.2 * w, 0.2 * h)
            if depth is None:
                continue
            ray_c = np.linalg.inv(cam["K"]) @ np.array([cx, cy, 1.0])
            by_size = ray_c * cam["K"][1, 1] * FACE_HEIGHT_M / h  # metres, camera axes
            point = cam["R"].T @ (depth * ray_c - cam["t"])
            obs.append({"shot_id": cam["shot_id"], "character": character, "frame_index": cam["frame_index"],
                        "key": cam["key"], "uv": (cx, cy), "face": point, "ray": unit(point - cam["center"]),
                        "face_units": h * depth / cam["K"][1, 1],
                        "head_cam": by_size + unit(by_size) * HEAD_DEPTH_M})
    return obs


def views(npz, frames, faces, anchor):
    """Per VGGT set: cameras, face observations and depth in metres, in the frame of the anchor's first key frame."""
    by_key = {f["key"]: f for f in frames}
    out = {}
    for name in dict.fromkeys(npz["sets"].tolist()):
        idx = np.where(npz["sets"] == name)[0]
        sub = {k: npz[k][idx] for k in PER_FRAME} | {k: npz[k] for k in ("original_size", "model_size")}
        cams = camera_records(sub, [by_key[str(k)] for k in sub["keys"]])
        obs = face_points(sub, cams, faces)
        ref = [o["face_units"] for o in obs if o["shot_id"] == anchor]
        units = float(np.median(ref)) / FACE_HEIGHT_M
        for c in cams:
            c["t"], c["center"] = c["t"] / units, c["center"] / units
        sub["depth"] = sub["depth"] / units
        for o in obs:
            o["face"] = o["face"] / units
            o["head"] = o["face"] + o["ray"] * HEAD_DEPTH_M
        out[name] = {"sub": sub, "cams": cams, "obs": obs, "units": units}
    return out


def head_pixel(person):
    """Mean of the confident head keypoints (nose, eyes, ears), else a point near the top of the box."""
    pts = [(x, y) for x, y, s in person["keypoints"][:5] if s > 0]
    if pts:
        return tuple(np.mean(pts, axis=0))
    x, y, w, h = person["bbox_xywh"]
    return x + w / 2, y + 0.1 * h


def inside(uv, box):
    x, y, w, h = box
    return x <= uv[0] <= x + w and y <= uv[1] <= y + h


def project(cam, point):
    x = cam["K"] @ (cam["R"] @ point + cam["t"])
    return (x[0] / x[2], x[1] / x[2]) if x[2] > 0 else None


def heads_by_elimination(view, persons, missing):
    """Head of the one character the anchor shows without a face box: the one person box that holds neither a face
    box nor the projection of a located character's head."""
    if len(missing) != 1:
        return {}, f"{len(missing)} characters lack a face in the anchor; elimination needs exactly one"
    name = next(iter(missing))
    located = median_heads(view["obs"])
    pts = []
    for cam in view["cams"]:
        here = [o["uv"] for o in view["obs"] if o["key"] == cam["key"]]
        here += [uv for uv in (project(cam, h) for h in located.values()) if uv is not None]
        left = [p for p in persons.get(cam["key"], []) if not any(inside(uv, p["bbox_xywh"]) for uv in here)]
        if len(left) != 1:
            continue
        u, v = head_pixel(left[0])
        size = 0.06 * left[0]["bbox_xywh"][3]
        depth = sample_depth(view["sub"], cam, u, v, size, size)
        if depth is None:
            continue
        ray_c = np.linalg.inv(cam["K"]) @ np.array([u, v, 1.0])
        point = cam["R"].T @ (depth * ray_c - cam["t"])
        pts.append(point + unit(point - cam["center"]) * HEAD_DEPTH_M)
    if not pts:
        return {}, "no key frame with exactly one person box left over"
    return {name: np.median(pts, axis=0)}, f"{name}: {len(pts)} key frames"


def median_heads(obs):
    by = {}
    for o in obs:
        by.setdefault(o["character"], []).append(o["head"])
    return {k: np.median(v, axis=0) for k, v in by.items()}


def camera_side(view, anchor, shot_id, head, others):
    """Smallest top-view angle, at `head`, between the shot's camera and any of the other heads (degrees)."""
    up = unit(np.mean([c["up"] for c in view["cams"] if c["shot_id"] == anchor], axis=0))

    def flat(v):
        return unit(v - (v @ up) * up)
    cam = flat(np.mean([c["center"] for c in view["cams"] if c["shot_id"] == shot_id], axis=0) - head)
    return min(math.degrees(math.acos(max(-1., min(1., float(cam @ flat(o - head)))))) for o in others)


def register(sets, anchor, extra, closeups):
    """Per shot: placement and residuals against the heads the anchor gives in the same VGGT set."""
    out = {}
    for name, view in sets.items():
        if name == anchor:
            continue
        ref = median_heads([o for o in view["obs"] if o["shot_id"] == anchor]) | extra
        own = median_heads([o for o in view["obs"] if o["shot_id"] == name])
        residual = {c: round(float(np.linalg.norm(h - ref[c])), 3) for c, h in own.items() if c in ref}
        side = None
        if len(own) == 1 and len(ref) > 1:
            (c, h), = own.items()
            side = round(camera_side(view, anchor, name, h, [p for k, p in ref.items() if k != c]), 1)
        if not own or not residual:
            placement = "unverified"
        else:
            placement = "vggt" if (max(residual.values()) <= REGISTER_TOL_M and name not in closeups
                                   and (side is None or side <= BEHIND_DEG)) else "prior"
        out[name] = {"placement": placement, "residual_m": residual, "closeup": name in closeups, "side_deg": side}
    return out


def subjects_and_scale(faces, order):
    subject, scale = {}, {}
    for shot_id in order:
        entries = [e for (sid, _), e in faces.items() if sid == shot_id]
        if not entries:
            continue
        count = {}
        for e in entries:
            count[e["character"]] = count.get(e["character"], 0) + len(e["frames"])
        subject[shot_id] = max(count, key=count.get)
        scale[shot_id] = float(np.median([f["bbox_xywh"][3] for e in entries for f in e["frames"]]))
    return subject, scale


def partner(shot_id, order, subject, scale, heads):
    """Subject of the nearest shot, either side, that shows another located character; ties go to closer shot size."""
    i, me = order.index(shot_id), subject.get(shot_id)
    found = []
    for step in (-1, 1):
        j = i + step
        while 0 <= j < len(order):
            other = subject.get(order[j])
            if other and other != me and other in heads:
                found.append((abs(j - i), abs(math.log(scale[order[j]] / scale[shot_id])), step > 0, other))
                break
            j += step
    return min(found)[3] if found else None


def turn(axis, theta):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(theta) * k + (1 - math.cos(theta)) * k @ k


def place_by_prior(view, shot_id, subject, other, heads, up):
    """Key frame cameras turned about the subject's vertical axis onto the line from the subject to the other."""
    L, P = heads[subject], heads[other]
    e1 = unit(np.cross(up, [1., 0., 0.]) if abs(up[0]) < 0.9 else np.cross(up, [0., 1., 0.]))
    e2 = np.cross(up, e1)

    def azimuth(v):
        return math.atan2(v @ e2, v @ e1)
    goal = azimuth(P - L)
    own = [o for o in view["obs"] if o["shot_id"] == shot_id and o["character"] == subject]
    fallback = np.median([o["head_cam"] for o in own], axis=0)
    out = []
    for cam in (c for c in view["cams"] if c["shot_id"] == shot_id):
        x = next((o["head_cam"] for o in own if o["key"] == cam["key"]), fallback)
        v0 = -cam["R"].T @ x  # subject head to camera, world axes, before turning
        Q = turn(up, goal - azimuth(v0))
        R = cam["R"] @ Q.T
        center = L + Q @ v0
        out.append({**cam, "R": R, "t": -R @ center, "center": center, "forward": R.T @ np.array([0., 0., 1.]),
                    "up": -R.T @ np.array([0., 1., 0.])})
    return out


def ransac_plane(points, up, rng, iterations=600, tol=1.0):
    best, best_n = None, 0
    for _ in range(iterations):
        p = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n = unit(n)
        if n @ up < 0:
            n = -n
        if math.degrees(math.acos(min(1., n @ up))) > UP_TOL_DEG:
            continue
        inliers = np.abs((points - p[0]) @ n) < tol
        if inliers.sum() > best_n:
            best, best_n = (n, p[0]), int(inliers.sum())
    if best is None:
        return None, 0
    n, p0 = best
    inl = points[np.abs((points - p0) @ n) < tol]
    centroid = inl.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((inl - centroid).T))  # 3×3; smallest eigenvalue first
    n = unit(vectors[:, 0]) if vectors[:, 0] @ up > 0 else -unit(vectors[:, 0])
    return (n, centroid), best_n


def table_plane(view, heads, up, rng):
    sub, pts = view["sub"], []
    w0, h0 = sub["original_size"]
    for cam in view["cams"]:
        d, c = sub["depth"][cam["index"]], sub["depth_conf"][cam["index"]]
        h1, w1 = d.shape
        vv, uu = np.mgrid[0:h1:3, 0:w1:3]
        dd, cc = d[vv, uu], c[vv, uu]
        keep = cc >= np.percentile(cc, 50)
        uv1 = np.stack([uu[keep] * w0 / w1, vv[keep] * h0 / h1, np.ones(keep.sum())], axis=1)
        xc = (np.linalg.inv(cam["K"]) @ uv1.T).T * dd[keep][:, None]
        pts.append((xc - cam["t"]) @ cam["R"])
    pts = np.concatenate(pts)
    centroid = np.mean(list(heads.values()), axis=0)
    height = (pts - centroid) @ up
    flat = (pts - centroid) - np.outer(height, up)
    keep = (height < -TABLE_BAND_M[0]) & (height > -TABLE_BAND_M[1]) & (np.linalg.norm(flat, axis=1) < TABLE_RADIUS_M)
    cand = pts[keep]
    if len(cand) < 500:
        return None, {"candidates": int(len(cand))}
    if len(cand) > 120000:
        cand = cand[rng.choice(len(cand), 120000, replace=False)]
    plane, n_in = ransac_plane(cand, up, rng, tol=RANSAC_TOL_M)
    return plane, {"candidates": int(len(cand)), "inliers": n_in, "inlier_share": round(n_in / len(cand), 3)}


def build_world(npz, frames, faces, anchor, order, has_table, persons=None, seed=0):
    rng = np.random.default_rng(seed)
    sets = views(npz, frames, faces, anchor)
    base = sets[anchor]
    characters = {e["character"] for e in faces.values()}
    extra, elimination = {}, None
    missing = characters - {o["character"] for o in base["obs"]}
    if missing and persons is not None:
        extra, elimination = heads_by_elimination(base, persons, missing)
    subject, scale = subjects_and_scale(faces, order)
    height = float(npz["original_size"][1])
    closeups = {s for s, h in scale.items() if h >= CLOSEUP_FACE_SHARE * height}
    status = register(sets, anchor, extra, closeups)
    used = list(base["obs"]) + [o for name, s in status.items() if s["placement"] == "vggt"
                                for o in sets[name]["obs"] if o["shot_id"] == name]
    heads = median_heads(used) | {k: v for k, v in extra.items() if k not in median_heads(used)}
    cams = list(base["cams"]) + [c for name, s in status.items() if s["placement"] in ("vggt", "unverified")
                                 for c in sets[name]["cams"] if c["shot_id"] == name]
    up = unit(np.mean([c["up"] for c in cams], axis=0))
    table, table_info = None, {"searched": has_table}
    if has_table and heads:
        plane, info = table_plane(base, heads, up, rng)
        table_info.update(info)
        if plane is not None and info["inlier_share"] >= 0.05:
            up = plane[0]
            table = {"normal": plane[0], "point": plane[1], "source": "ransac_plane"}
        else:
            eye = np.mean(list(heads.values()), axis=0)
            table = {"normal": up, "point": eye - up * EYE_OVER_TABLE_M, "source": "eye_height_fallback"}
    for name, s in status.items():
        if s["placement"] != "prior":
            continue
        other = partner(name, order, subject, scale, heads)
        if other is None or subject.get(name) not in heads:
            s["placement"] = "unverified"
            cams += [c for c in sets[name]["cams"] if c["shot_id"] == name]
            continue
        s.update(subject=subject[name], partner=other)
        cams += place_by_prior(sets[name], name, subject[name], other, heads, up)
    plates = {}
    if table:
        n, p0 = table["normal"], table["point"]
        feet = {k: h - ((h - p0) @ n) * n for k, h in heads.items()}
        centre = np.mean(list(feet.values()), axis=0)
        table["centre"] = centre
        for k, f in feet.items():
            toward = centre - f
            plates[k] = f + unit(toward) * PLATE_M if np.linalg.norm(toward) > 1e-6 else f
        table["head_over_table_m"] = {k: round(float((h - p0) @ n), 3) for k, h in heads.items()}
    sources = {k: ("anchor_person_box" if k in extra and k not in median_heads(used) else "face_boxes") for k in heads}
    return {"cams": cams, "used": used, "heads": heads, "sources": sources, "up": up, "table": table,
            "table_info": table_info, "plates": plates, "status": status, "elimination": elimination,
            "units": {k: round(v["units"], 5) for k, v in sets.items()}}


def summarise(world, anchor):
    def v(x):
        return [round(float(a), 5) for a in x]
    up = world["up"]
    shots_out = {}
    for cam in sorted(world["cams"], key=lambda c: (c["shot_id"], c["frame_index"])):
        s = shots_out.setdefault(cam["shot_id"], {"keyframes": []})
        tilt = math.degrees(math.asin(max(-1., min(1., float(cam["forward"] @ up)))))
        s["keyframes"].append({"frame_index": cam["frame_index"], "R": [v(r) for r in cam["R"]], "t": v(cam["t"]),
                               "K": [v(r) for r in cam["K"]], "center": v(cam["center"]),
                               "forward": v(cam["forward"]), "tilt_deg": round(tilt, 1)})
    for sid, s in shots_out.items():
        s.update({"placement": "anchor"} if sid == anchor else world["status"][sid])
    people = {}
    for k, h in world["heads"].items():
        own = [o for o in world["used"] if o["character"] == k]
        people[k] = {"head": v(h), "source": world["sources"][k], "observations": len(own),
                     "shots": sorted({o["shot_id"] for o in own}),
                     "spread_m": round(float(np.median([np.linalg.norm(o["head"] - h) for o in own])), 3) if own else None}
    out = {"units_per_metre": 1.0, "anchor_shot": anchor, "up": v(up), "people": people, "shots": shots_out,
           "table": None, "table_search": world["table_info"], "plates": {k: v(p) for k, p in world["plates"].items()},
           "elimination": world["elimination"], "vggt_units_per_metre": world["units"]}
    if world["table"]:
        t = world["table"]
        out["table"] = {"normal": v(t["normal"]), "point": v(t["point"]), "centre": v(t["centre"]),
                        "source": t["source"], "head_over_table_m": t["head_over_table_m"]}
    return out


DINING_WORDS = ("plate", "dish", "dining", "meal", "food", "bowl")


def has_table(stage03, shot_ids):
    """A dining table: Stage03 names a table and something to eat from. Plates are the only table targets, so a
    worktable or desk without them is not searched."""
    data = stage03["shots"] if isinstance(stage03, dict) else stage03
    labels = {o["label"] for s in data if s.get("shot_id") in shot_ids for o in s.get("objects", [])}
    tables = {x for x in labels if "table" in x.lower()}
    dining = {x for x in labels if any(w in x.lower() for w in DINING_WORDS)}
    return bool(tables and dining), sorted(tables | dining)


PLACEMENT_COLOURS = {"anchor": "#111111", "vggt": "#2c6fbb", "prior": "#e67e22", "unverified": "#aaaaaa"}


def figure(scene, path):
    """Top view with the anchor camera looking up the page."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    up = np.array(scene["up"])
    f0 = np.array(scene["shots"][scene["anchor_shot"]]["keyframes"][0]["forward"])
    e2 = unit(f0 - (f0 @ up) * up)  # page up
    e1 = np.cross(e2, up)  # page right

    def xy(p):
        p = np.asarray(p)
        return p @ e1, p @ e2
    fig, ax = plt.subplots(figsize=(8, 8))
    for k, p in scene["people"].items():
        x, y = xy(p["head"])
        ax.scatter([x], [y], s=220, color="#c0392b", zorder=3)
        ax.annotate(f"{k}\n±{p['spread_m']} m", (x, y), textcoords="offset points", xytext=(8, 8), fontsize=10)
    for k, p in scene["plates"].items():
        x, y = xy(p)
        ax.scatter([x], [y], s=80, marker="s", color="#7f8c8d", zorder=2)
    if scene["table"]:
        x, y = xy(scene["table"]["centre"])
        r = max([math.dist(xy(p), (x, y)) for p in scene["plates"].values()] + [0.3]) + 0.15
        ax.add_patch(plt.Circle((x, y), r, fill=False, color="#8e6e53"))
    for sid, s in scene["shots"].items():
        k = s["keyframes"][0]
        x, y = xy(k["center"])
        fx, fy = xy(k["forward"])
        colour = PLACEMENT_COLOURS[s["placement"]]
        ax.scatter([x], [y], s=12, color=colour)
        ax.annotate("", (x + 0.4 * fx, y + 0.4 * fy), (x, y), arrowprops={"arrowstyle": "->", "color": colour})
        ax.text(x, y, sid[-3:], fontsize=7, color=colour)
    for name, colour in PLACEMENT_COLOURS.items():
        ax.scatter([], [], color=colour, label=name)
    ax.legend(loc="lower right", fontsize=8, title="camera placement")
    ax.set_aspect("equal")
    ax.set_xlabel("metres")
    ax.set_title("Top view · heads (red), plates (grey), cameras (shot number, view direction)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def readme(doc):
    s = doc["scene"]
    lines = [f"# {doc['sequence_id']} · Stage06.1 scene3d ({VERSION})", "",
             "Machine geometry, not reviewed. `top_view.png` shows heads, plates and cameras.", "",
             f"- Anchor: {s['anchor_shot']} · key frames {doc['keyframes']} from {len(s['shots'])} shots",
             f"- Table: {s['table']['source'] if s['table'] else 'none'} · search {s['table_search']}",
             f"- Person box elimination: {s['elimination'] or 'not needed'}",
             "", "| Character | Source | Shots | Observations | Spread m | Head over table m |",
             "| --- | --- | --- | --- | --- | --- |"]
    for k, p in s["people"].items():
        over = (s["table"] or {}).get("head_over_table_m", {}).get(k, "–")
        lines.append(f"| {k} | {p['source']} | {len(p['shots'])} | {p['observations']} | {p['spread_m']} | {over} |")
    lines += ["", f"Side °: a single's camera to the nearest other head, top view at the subject; above {BEHIND_DEG:.0f} "
              "the camera is behind the subject and the shot goes to the prior.", "",
              "| Shot | Placement | Residual m | Side ° | Reverse-shot partner | Camera tilt ° |",
              "| --- | --- | --- | --- | --- | --- |"]
    for sid, sh in s["shots"].items():
        res = "; ".join(f"{c} {r}" for c, r in sh.get("residual_m", {}).items()) or "–"
        tilt = ", ".join(str(k["tilt_deg"]) for k in sh["keyframes"])
        side = sh.get("side_deg")
        lines.append(f"| {sid} | {sh['placement']} | {res} | {'–' if side is None else side} | "
                     f"{sh.get('partner', '–')} | {tilt} |")
    return "\n".join(lines) + "\n"


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    timeline, mapping, stage03 = read(args.timeline), read(args.mapping), read(args.stage03)
    shot_list = shots(timeline)
    order = [s["shot_id"] for s in shot_list]
    faces = boxes(timeline, mapping)
    table, hits = has_table(stage03, set(order))
    frames = pick_keyframes(shot_list, faces, args.per_shot)
    anchor = choose_anchor(frames, faces)
    if anchor is None:
        raise ValueError("no shot shows two located characters; scene3d needs an anchor shot")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        located = {c for f in frames if f["shot_id"] == anchor for c, _ in faces_at(faces, anchor, f["frame_index"])}
        need_persons = bool({e["character"] for e in faces.values()} - located)
        persons, person_model, reused = None, None, None
        if args.reuse:
            npz = dict(np.load(args.reuse / "vggt.npz"))
            if set(npz["keys"].tolist()) != {f["key"] for f in frames}:
                raise ValueError(f"{args.reuse}: key frames differ from this sequence's")
            reused = {"dir": str(args.reuse), "vggt_npz_sha256": sha256_file(args.reuse / "vggt.npz")}
            if need_persons:
                persons, person_model = read_persons(args.reuse / "persons.json")
        else:
            extract(args.video, frames, staged / "frames")
            npz = run_vggt(frame_sets(frames, anchor), staged, args)
            if need_persons:
                persons, person_model = run_persons([f for f in frames if f["shot_id"] == anchor], staged, args)
        world = build_world(npz, frames, faces, anchor, order, table, persons)
        scene = summarise(world, anchor)
        doc = {"schema_version": VERSION, "movie_id": timeline["movie_id"], "sequence_id": timeline["sequence_id"],
               "human_verified": False, "keyframes": len(frames), "table_objects_stage03": hits,
               "method": {"face_height_m": FACE_HEIGHT_M, "head_depth_m": HEAD_DEPTH_M,
                          "register_tol_m": REGISTER_TOL_M, "behind_deg": BEHIND_DEG,
                          "closeup_face_share": CLOSEUP_FACE_SHARE, "plate_m": PLATE_M,
                          "eye_over_table_m": EYE_OVER_TABLE_M, "table_band_m": TABLE_BAND_M,
                          "table_radius_m": TABLE_RADIUS_M, "ransac_tol_m": RANSAC_TOL_M,
                          "model": str(npz["model"]), "person_model": person_model,
                          "axes": "world = anchor's first key frame camera (OpenCV axes), metres"},
               "sources": {name: {"file": str(p), "sha256": sha256_file(p)} for name, p in
                           (("timeline", args.timeline), ("mapping", args.mapping), ("stage03", args.stage03))}
               | {"video": {"file": str(args.video)}} | ({"reused_vggt": reused} if reused else {}),
               "frames": [{k: f[k] for k in ("key", "shot_id", "frame_index")} for f in frames], "scene": scene}
        write_json(staged / "scene3d.json", doc)
        figure(scene, staged / "top_view.png")
        (staged / "README.md").write_text(readme(doc), encoding="utf-8")
        staged.rename(output)
    placed = {}
    for sh in scene["shots"].values():
        placed[sh["placement"]] = placed.get(sh["placement"], 0) + 1
    print(f"anchor {anchor}, people {sorted(scene['people'])}, placements {placed}, "
          f"table {scene['table'] is not None} → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timeline", required=True, type=Path, help="Stage06.2 sequence_gaze_timeline.json")
    parser.add_argument("--mapping", required=True, type=Path, help="character_track_mapping.json")
    parser.add_argument("--stage03", required=True, type=Path, help="Stage03_<movie>.json")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--per-shot", type=int, default=2, help="key frames per shot (one more above 8 s)")
    parser.add_argument("--conda", type=Path, default=Path(shutil.which("conda") or Path.home() / "miniforge3/bin/conda"))
    parser.add_argument("--env", default="vggt", help="conda env with VGGT and torchvision")
    parser.add_argument("--vggt-model", default=str(Path.home() / "tools/vggt/weights/VGGT-1B"),
                        help="local VGGT weights folder or Hugging Face id")
    parser.add_argument("--memory", default="6G", help="MemoryMax for the VGGT and person-box processes")
    parser.add_argument("--reuse", type=Path, help="earlier scene3d run of this sequence: take its vggt.npz and persons.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
