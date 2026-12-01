"""Seeded per-group samples of machine rows and marked review clips, for precision checks by a reviewer.

Clips are film frames and stay in `reports/`.
"""

import random
import subprocess

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def draw(rows, group_of, groups, per_group, seed):
    """{group: (population, sample)} with up to `per_group` rows per group; each sample is in time order."""
    rng = random.Random(seed)
    out = {}
    for g in groups:
        population = [r for r in rows if group_of(r) == g]
        picked = rng.sample(population, min(per_group, len(population)))
        out[g] = (len(population), sorted(picked, key=lambda r: r["start_s"]))
    return out


def clip(video, start_s, end_s, label, pad, path, max_s=None):
    """Cut [start − pad, end + pad) with a red frame over [start, end) and `label` top left.

    With `max_s`, the marked window is cut short at `max_s` seconds. Returns the window in clip seconds.
    """
    if max_s is not None:
        end_s = min(end_s, start_s + max_s)
    start = max(0., start_s - pad)
    a, b = start_s - start, end_s - start
    vf = (f"scale=960:-2,drawbox=x=0:y=0:w=iw:h=ih:color=red@0.9:t=10:enable='between(t,{a:.3f},{b:.3f})',"
          f"drawtext=fontfile={FONT}:text='{label}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6")
    subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{b + pad:.3f}", "-i", str(video),
                    "-vf", vf, "-c:v", "libx264", "-crf", "20", "-preset", "fast", "-c:a", "aac", "-b:a", "96k",
                    "-y", str(path)], check=True)
    return round(a, 2), round(b, 2)
