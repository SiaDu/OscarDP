"""Per-frame 3D gaze with UniGaze for given face boxes; runs in the `unigaze` conda env from the UniGaze checkout.

Run as `conda run -n unigaze python <this file> --faces faces.json --output gaze.parquet --unigaze <checkout>`.
`faces.json` holds the video, fps and per-shot camera matrices (full-frame pixels) and one item per face:
{shot_id, track_id, frame_index, bbox_xywh}. For each face, FAN finds 68 landmarks inside the given box; six of them
and a generic 3D face model give the head pose (PnP) in the shot's camera; the face is normalised as in ETH-XGaze
(focal 960, distance 600 mm, 224 px) and UniGaze predicts gaze, which is turned back into the shot camera.
`gaze_*` is the unit direction from the face toward what it looks at, camera axes x right, y down, z forward.
"""

import argparse
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

FOCAL_NORM, DISTANCE_NORM, ROI = 960, 600, (224, 224)
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
SIX = [36, 39, 42, 45, 31, 35]  # eye corners and nose wings in the 68-point scheme


def frames_of(video, fps, wanted):
    """Yield (frame_index, BGR image) for the wanted frame indices, decoding once in time order."""
    wanted = sorted(set(wanted))
    runs = []
    for index in wanted:
        if runs and index - runs[-1][-1] <= 48:
            runs[-1].append(index)
        else:
            runs.append([index])
    container = av.open(video)
    stream = container.streams.video[0]
    for run in runs:
        want, last = set(run), run[-1]
        container.seek(max(0, int((run[0] / fps - 2.0) / stream.time_base)), stream=stream, backward=True)
        for frame in container.decode(stream):
            index = int(round(frame.time * fps))
            if index in want:
                yield index, frame.to_ndarray(format="bgr24")
            if index >= last:
                break
    container.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--unigaze", required=True, help="UniGaze checkout (for gazelib and the face model)")
    parser.add_argument("--model", default="unigaze_h14_joint")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    root = Path(args.unigaze) / "unigaze"
    sys.path.insert(0, str(root))
    from gazelib.gaze.gaze_utils import pitchyaw_to_vector
    from gazelib.gaze.normalize import estimateHeadPose, normalize
    from gazelib.label_transform import get_face_center_by_nose
    import face_alignment
    import unigaze

    spec = json.load(open(args.faces))
    face_model_all = np.loadtxt(root / "data" / "face_model.txt")
    face_pts = face_model_all[[20, 23, 26, 29, 15, 19], :].reshape(6, 1, 3)
    cams = {k: np.array(v, dtype=float) for k, v in spec["camera_matrix"].items()}
    by_frame = {}
    for item in spec["faces"]:
        by_frame.setdefault(item["frame_index"], []).append(item)
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device="cuda",
                                      compile=False)
    model = unigaze.load(args.model, device="cuda").eval()
    rows, crops, keep = [], [], []
    previews = Path(args.output).with_suffix("")
    previews.mkdir(parents=True, exist_ok=True)
    shown = {}

    def flush():
        if not crops:
            return
        x = torch.from_numpy(np.stack(crops)).float().cuda()
        with torch.no_grad():
            out = model(x)["pred_gaze"].float().cpu().numpy()
        for (row, R), py in zip(keep, out, strict=True):
            v = -pitchyaw_to_vector(py.reshape(1, 2)).reshape(3)  # model target is face minus gaze point
            g = np.linalg.inv(R) @ v
            g /= np.linalg.norm(g)
            row.update(ok=True, gaze_x=float(g[0]), gaze_y=float(g[1]), gaze_z=float(g[2]),
                       norm_pitch=float(py[0]), norm_yaw=float(py[1]))
        crops.clear()
        keep.clear()

    for index, image in frames_of(spec["video"], spec["fps"], by_frame):
        rgb = image[:, :, ::-1]
        for item in by_frame[index]:
            x, y, w, h = item["bbox_xywh"]
            row = {"shot_id": item["shot_id"], "track_id": item["track_id"], "frame_index": index, "ok": False,
                   "reason": None, "bbox_w": float(w), "bbox_h": float(h)}
            rows.append(row)
            found = fa.get_landmarks_from_image(rgb, detected_faces=[[x, y, x + w, y + h, 1.0]],
                                                return_landmark_score=True)
            if not found or found[0] is None or len(found[0]) == 0:
                row["reason"] = "no_landmarks"
                continue
            lm, score = found[0][0], found[1][0]
            row["landmark_score"] = float(np.mean(score))
            cam = cams[item["shot_id"]]
            pts = lm[SIX].astype(float).reshape(6, 1, 2)
            try:
                hr, ht = estimateHeadPose(pts, face_pts, cam, np.zeros((1, 5)))
            except cv2.error:
                row["reason"] = "pnp_failed"
                continue
            hR = cv2.Rodrigues(hr)[0]
            center, _ = get_face_center_by_nose(hR=hR, ht=ht, face_model_load=face_model_all)
            if center[2, 0] <= 0:
                row["reason"] = "face_behind_camera"
                continue
            img_n, R, hR_norm, _, _, _ = normalize(image, lm, FOCAL_NORM, DISTANCE_NORM, ROI, center, hr, ht, cam)
            head = np.degrees([np.arcsin(hR_norm[1, 2]), np.arctan2(hR_norm[0, 2], hR_norm[2, 2])])
            row.update(head_pitch_norm=float(head[0]), head_yaw_norm=float(head[1]),
                       face_x=float(center[0, 0]), face_y=float(center[1, 0]), face_z=float(center[2, 0]),
                       head_rx=float(hr[0, 0]), head_ry=float(hr[1, 0]), head_rz=float(hr[2, 0]))
            key = item["track_id"]
            if shown.get(key, 0) < 3 and index % 12 == 0:
                cv2.imwrite(str(previews / f"{key}_{index}.jpg"), img_n)
                shown[key] = shown.get(key, 0) + 1
            crops.append(((img_n[:, :, ::-1] / 255. - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))
            keep.append((row, R))
            if len(crops) >= args.batch:
                flush()
    flush()
    missing = sum(len(v) for v in by_frame.values()) - len(rows)
    columns = sorted({k for r in rows for k in r})
    table = pa.Table.from_pylist([{k: r.get(k) for k in columns} for r in rows])
    pq.write_table(table, args.output)
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} faces with gaze, {missing} not decoded → {args.output}")


if __name__ == "__main__":
    main()
