"""Generic articulation from audio with ARTalk; runs in the `artalk` conda env, from the ARTalk checkout.

Not imported by oscardp (the main environment has no torch). `oscardp.stage07.articulation` calls it with
`conda run -n artalk python <this file> ...` and reads the .npz it writes.

For each style (`default` = no style clip), ARTalk predicts FLAME motion at 25 fps: 100 expression values and a
6-value pose (global, jaw; axis-angle). Mouth measures are taken on a mean-shape FLAME mesh with no global or neck
rotation, so only expression and jaw remain. The same measures are computed for Pixel3DMM frames (expression and jaw
from `--fits`) with the same FLAME model, so both sources are compared as geometry, not as parameters.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

FPS = 25.0
MEASURES = ("aperture_mm", "width_mm", "protrusion_mm", "jaw_drop_mm")


def landmarks(verts, faces, lmk_faces, lmk_bary):
    """68 landmarks from the FLAME barycentric embedding; verts (N, V, 3)."""
    tri = verts[:, faces[lmk_faces]]  # N, 68, 3, 3
    return np.einsum("lk,nlkd->nld", lmk_bary, tri)


def mouth(lmk):
    """Mouth geometry in mm on a head with no rotation (FLAME: y up, z forward)."""
    d = lambda a, b: np.linalg.norm(lmk[:, a] - lmk[:, b], axis=-1)
    aperture = (d(61, 67) + d(62, 66) + d(63, 65)) / 3
    width = d(48, 54)
    protrusion = lmk[:, [51, 57], 2].mean(1) - lmk[:, [48, 54], 2].mean(1)
    jaw_drop = lmk[:, 30, 1] - lmk[:, 8, 1]
    return 1000 * np.stack([aperture, width, protrusion, jaw_drop], axis=1)


def verts_for(flame, exp, jaw):
    """Mean-shape FLAME vertices for expression (N, 100) and jaw axis-angle (N, 3)."""
    out = []
    for k in range(0, len(exp), 256):
        e = torch.as_tensor(exp[k:k + 256], dtype=torch.float32, device="cuda")
        j = torch.as_tensor(jaw[k:k + 256], dtype=torch.float32, device="cuda")
        pose = torch.cat([torch.zeros_like(j), j], dim=1)
        shape = torch.zeros(len(e), 300, device="cuda")
        out.append(flame(shape_params=shape, expression_params=e, pose_params=pose).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, type=Path, help="mono wav; resampled to 16 kHz")
    parser.add_argument("--styles", nargs="+", default=["default"])
    parser.add_argument("--embedding", required=True, type=Path, help="FLAME2020 landmark_embedding.npy")
    parser.add_argument("--fits", type=Path, help="npz with exp (N,100) and jaw6d (N,6) from Pixel3DMM")
    parser.add_argument("--repeat", type=int, default=1, help="runs per style, to check determinism")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from artalk import BitwiseARModel
    from artalk.flame_model import FLAMEModel
    from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix

    torch.manual_seed(0)
    configs = json.loads(Path("assets/config.json").read_text())
    configs["AR_CONFIG"]["AUDIO_ENCODER"] = "wav2vec"
    model = BitwiseARModel(configs).eval().cuda()
    model.load_state_dict(torch.load("assets/ARTalk_wav2vec.pt", map_location="cpu", weights_only=True), strict=True)
    flame = FLAMEModel(n_shape=300, n_exp=100, scale=1.0, no_lmks=True).cuda()
    faces = flame.get_faces().cpu().numpy()
    emb = np.load(args.embedding, allow_pickle=True, encoding="latin1")[()]
    lmk_faces = np.asarray(emb["full_lmk_faces_idx"])[0].astype(int)
    lmk_bary = np.asarray(emb["full_lmk_bary_coords"])[0]
    audio, sr = torchaudio.load(str(args.audio))
    audio = torchaudio.transforms.Resample(sr, 16000)(audio).mean(dim=0)
    result = {"measures": np.array(MEASURES), "fps": FPS, "styles": np.array(args.styles),
              "flame_vertices": flame.v_template.shape[0]}
    for style in args.styles:
        clip = None if style == "default" else torch.load(f"assets/style_motion/{style}.pt", map_location="cpu",
                                                         weights_only=True)[None].cuda()
        runs = []
        for _ in range(args.repeat):
            with torch.no_grad():
                motion = model.inference({"audio": audio[None].cuda(), "style_motion": clip}, with_gtmotion=False)[0]
            motion = motion.float().cpu().numpy()
            runs.append(motion)
        result[f"motion_{style}"] = runs[0]
        if args.repeat > 1:
            result[f"repeat_max_diff_{style}"] = max(float(np.abs(r - runs[0]).max()) for r in runs[1:])
        verts = verts_for(flame, runs[0][:, :100], runs[0][:, 103:106])
        result[f"mouth_{style}"] = mouth(landmarks(verts, faces, lmk_faces, lmk_bary))
    if args.fits:
        fits = np.load(args.fits)
        jaw = matrix_to_axis_angle(rotation_6d_to_matrix(torch.as_tensor(fits["jaw6d"]))).numpy()
        verts = verts_for(flame, fits["exp"], jaw)
        result["mouth_fits"] = mouth(landmarks(verts, faces, lmk_faces, lmk_bary))
    np.savez(args.out, **result)
    print(json.dumps({"frames": {s: len(result[f"motion_{s}"]) for s in args.styles},
                      "fits": len(result.get("mouth_fits", [])), "audio_s": len(audio) / 16000}))


if __name__ == "__main__":
    main()
