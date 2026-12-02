"""Person boxes and COCO keypoints with torchvision Keypoint R-CNN; runs in the `vggt` conda env (it has torchvision).

Run as `conda run -n vggt python <this file> --frames frames.json --output persons.json`. `frames.json` lists
{"key", "path"} entries. Each person above --min-score gets its box (x, y, w, h, full-frame pixels), score and 17
keypoints [x, y, score] (COCO order: nose, eyes, ears, shoulders, ...). Weights come from the torchvision cache.
"""

import argparse
import json

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-score", type=float, default=0.7)
    args = parser.parse_args()
    frames = json.load(open(args.frames))
    weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    model = keypointrcnn_resnet50_fpn(weights=weights).cuda().eval()
    out = []
    for f in frames:
        img = np.asarray(Image.open(f["path"]).convert("RGB"), dtype=np.float32) / 255.
        with torch.no_grad():
            pred = model([torch.from_numpy(img).permute(2, 0, 1).cuda()])[0]
        persons = []
        for box, score, kp, kps in zip(pred["boxes"], pred["scores"], pred["keypoints"], pred["keypoints_scores"],
                                       strict=True):
            if float(score) < args.min_score:
                continue
            x0, y0, x1, y1 = box.tolist()
            persons.append({"bbox_xywh": [x0, y0, x1 - x0, y1 - y0], "score": round(float(score), 3),
                            "keypoints": [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(s), 2)]
                                          for p, s in zip(kp, kps, strict=True)]})
        out.append({"key": f["key"], "persons": persons})
    json.dump({"model": str(weights), "frames": out}, open(args.output, "w"))
    print(f"{sum(len(f['persons']) for f in out)} persons in {len(out)} frames → {args.output}")


if __name__ == "__main__":
    main()
