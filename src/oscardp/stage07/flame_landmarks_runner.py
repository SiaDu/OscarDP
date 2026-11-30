"""68 FLAME landmarks per frame on a mean-shape head with no global or neck rotation; runs in the `artalk` env.

Not imported by oscardp (the main environment has no torch). `oscardp.stage07.face_regions` calls it with
`conda run -n artalk python <this file> ...` from the ARTalk checkout, whose FLAME model is FLAME 2020.

Input npz: for each set NAME, `exp_NAME` (N, 100) and either `jaw_NAME` (N, 3, axis-angle) or `jaw6d_NAME` (N, 6).
Output npz: `lmk_NAME` (N, 68, 3) in mm, FLAME axes (x to the subject's left, y up, z forward).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from artalk_runner import landmarks, verts_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--embedding", required=True, type=Path, help="FLAME2020 landmark_embedding.npy")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from artalk.flame_model import FLAMEModel
    from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix

    flame = FLAMEModel(n_shape=300, n_exp=100, scale=1.0, no_lmks=True).cuda()
    faces = flame.get_faces().cpu().numpy()
    emb = np.load(args.embedding, allow_pickle=True, encoding="latin1")[()]
    lmk_faces = np.asarray(emb["full_lmk_faces_idx"])[0].astype(int)
    lmk_bary = np.asarray(emb["full_lmk_bary_coords"])[0]
    data = np.load(args.inputs)
    result, counts = {}, {}
    for key in sorted(k for k in data.files if k.startswith("exp_")):
        name = key[4:]
        if f"jaw_{name}" in data:
            jaw = data[f"jaw_{name}"]
        else:
            jaw = matrix_to_axis_angle(rotation_6d_to_matrix(torch.as_tensor(data[f"jaw6d_{name}"]))).numpy()
        verts = verts_for(flame, data[key], jaw)
        result[f"lmk_{name}"] = (1000 * landmarks(verts, faces, lmk_faces, lmk_bary)).astype(np.float32)
        counts[name] = len(verts)
    np.savez(args.out, **result)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
