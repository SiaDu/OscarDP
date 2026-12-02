"""Camera poses, intrinsics and depth for a set of key frames with VGGT; runs in the `vggt` conda env.

Run as `conda run -n vggt python <this file> --frames frames.json --output vggt.npz`. `frames.json` lists
{"key", "path"} entries, optionally with a "set" name; each set is reconstructed on its own with the model loaded once.
All frames must share one size. Frames are resized (not cropped) to width 518 and a height divisible by 14.
Extrinsics are OpenCV camera-from-world [R|t] in the frame of the first image of the frame's set; intrinsics are
returned for the original image size. Depth and its confidence stay at the model resolution.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

WIDTH = 518


def load(paths):
    images, size = [], None
    for path in paths:
        img = Image.open(path).convert("RGB")
        if size is None:
            size = img.size
            height = round(size[1] * WIDTH / size[0] / 14) * 14
        if img.size != size:
            raise ValueError(f"{path}: size {img.size} differs from {size}")
        img = img.resize((WIDTH, height), Image.Resampling.BICUBIC)
        images.append(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.).permute(2, 0, 1))
    return torch.stack(images), size, (WIDTH, height)


def load_model(name, device):
    """Build the camera and depth heads straight on the GPU and load local weights there (host RAM stays low)."""
    folder = Path(name)
    if not folder.is_dir():
        return VGGT.from_pretrained(name).to(device).eval()
    config = json.loads((folder / "config.json").read_text())
    with torch.device(device):
        model = VGGT(**config, enable_point=False, enable_track=False)
    state = load_file(str(folder / "model.safetensors"), device=device)
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    if missing:
        raise KeyError(f"weights lack {len(missing)} keys, e.g. {missing[:3]}")
    model.load_state_dict({k: v for k, v in state.items() if k in own})
    del state
    torch.cuda.empty_cache()
    return model.to(device).eval()  # buffers built from CPU tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="facebook/VGGT-1B")
    args = parser.parse_args()
    frames = json.load(open(args.frames))
    sets = {}
    for f in frames:
        sets.setdefault(f.get("set", "all"), []).append(f)
    device = "cuda"
    model = load_model(args.model, device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    out = {"keys": [], "sets": [], "extrinsic": [], "intrinsic": [], "depth": [], "depth_conf": []}
    for name, items in sets.items():
        images, (w0, h0), (w1, h1) = load([f["path"] for f in items])
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
            pred = model(images.to(device)[None])
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], (h1, w1))
        intrinsic = intrinsic[0].float().cpu().numpy()
        intrinsic[:, 0, :] /= w1 / w0
        intrinsic[:, 1, :] /= h1 / h0
        out["keys"] += [f["key"] for f in items]
        out["sets"] += [name] * len(items)
        out["extrinsic"].append(extrinsic[0].float().cpu().numpy())
        out["intrinsic"].append(intrinsic)
        out["depth"].append(pred["depth"][0, ..., 0].float().cpu().numpy())
        out["depth_conf"].append(pred["depth_conf"][0].float().cpu().numpy())
        print(f"set {name}: {len(items)} frames", flush=True)
    np.savez_compressed(
        args.output, keys=np.array(out["keys"]), sets=np.array(out["sets"]),
        **{k: np.concatenate(out[k]) for k in ("extrinsic", "intrinsic", "depth", "depth_conf")},
        original_size=np.array([w0, h0]), model_size=np.array([w1, h1]), model=np.array(args.model))
    print(f"{len(frames)} frames in {len(sets)} sets → {args.output}")


if __name__ == "__main__":
    main()
