# Stage05 FLAME measurement

`python -m oscardp.stage05.flame` fits FLAME per frame to selected face tracks with Pixel3DMM, which runs outside
the repo in its own conda env (`~/tools/pixel3dmm`, env `p3dmm`; see `AGENTS.md`). Continuous values only; events
and interpretation belong to later stages.

| Step | Rule |
| --- | --- |
| Frames | The track's Stage05.4 frames (static rows), decoded from the source movie at exact PTS |
| Crop | One fixed square around all of the track's 68-point landmarks, widened by 50 % of their size per side. Crops under 512 px are upscaled to 512 px, because Pixel3DMM's detectors reject small faces |
| Fit | Pixel3DMM preprocessing, normal and UV networks, tracking with default `configs/tracking.yaml` (FLAME2020 with jaw, MICA shape prior), capped with `systemd-run --user -p MemoryMax=10G` |
| Cache | The work folder is keyed by a hash of code version, Pixel3DMM commit, track, frames, crop and upscale; a cached fit is reused |
| Output | `flame_frames.parquet`, one row per track frame: expression (100), jaw / neck / eyes (6D), global rotation and translation, eyelids (2), camera, head pitch/yaw/roll (global × neck, Z·Y·X) and jaw opening. `flame_tracks.json` holds the per-track crop, shape (300), status and provenance |

A track that fails is recorded with its Pixel3DMM log path, and the run continues.

```sh
uv run python -m oscardp.stage05.flame --full-sequence reports/stage06_2/tt12300742/seq_006/full_sequence_001 \
  --track-mapping reports/stage06_3/tt12300742/seq_006/pilot_003/character_track_mapping.json \
  --video /path/to/tt12300742.mp4 --tracks shot_000211_track_001 ... --output-dir reports/stage05_flame/tt12300742/seq_006/pilot_003
```

## Bugonia seq_006 · pilot_003

- **Coverage.** 10 of the 11 reliable close-up tracks fitted (1990 frames, about 5–10 min per track on an RTX 3090).
  Don in shot 216 failed: Pixel3DMM's face parser found no face in some frames of the dark medium shot.
- **QC** (`reports/stage05_flame/tt12300742/seq_006/qc_001`):
  - **Head motion.** Agrees with OpenFace where the head moves (angular-speed r 0.69–0.90), and FLAME reports larger
    rotations.
  - **Shape.** Same-actor shapes differ by 1.65 mm (median) against 3.92 mm between actors.
  - **Eyelids.** Catch both 211 gaze-shift blinks (z 9.8 and 6.6) that OpenFace AU45 missed.
- **Shot 217 consistency.** The driver run matches the earlier manual run on full frames (pitch r 0.997, brow height
  r 0.956).

Limits: shape is fitted per track, not shared per actor; small, dark or three-quarter faces can fail. Pose still
leaks into expression: on 217 the brow height falls about 0.1 mm per degree of head pitch (r −0.65), so a real brow
raise during a nod shows only after a linear pitch correction (`reports/stage05_pixel3dmm/tt12300742/pilot_001`).
The leak does not come from the tracker's pose smoothing: lowering it from 2000 / 1000 to the expression value 50
left pitch unchanged (r 1.000, no lag) and the coupling the same (`smoothing_check_001`).
