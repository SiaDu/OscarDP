# Stage07 Hierarchical Affect & Explainable Acting — Legacy Prototype

Stage07 processes one continuous Bugonia excerpt. Original Stage01–05 outputs
and source movies/subtitles remain read-only. No detection, training, release,
hashing framework, annotation website or external inference API is introduced.
The user explicitly requested that the current assistant inspect the movie,
rather than using Gemini. There is no Gemini/OpenAI API client in this module.

The actual pilot combines local pretrained waveform SER with interactive
assistant visual/text analysis. This is a research representation prototype,
not a dataset release, verified identity/event annotation, or blind experiment.

## Legacy Compatibility and reserved Stage06

This is a module/metadata renumbering, not a new affect algorithm. Stage04.3 remains LLM Sequence Candidate Selection; Stage05 retains camera-relative measurements; Stage06 cross-shot gaze targets are **Planned / Not Implemented**. The old Stage06 acting CLI is not kept as an alias, so its namespace does not conflict with future gaze code.

New outputs use `reports/stage07/`, `stage07_input.json`, `stage07_prototype.json`, `stage07.research_input.v1` and `stage07.research_prototype.v1`. State/Event/Shot IDs, timestamps, scores and interpretation semantics are unchanged. **Legacy Compatibility:** the reader still consumes the immutable Stage05.6 `stage06_input_pilot.json` packet and can read an old `stage06_input.json` preparation without editing it. Old `reports/stage06/` runs are never completed or overwritten by Stage07. Saved legacy assistant annotations can be supplied as read-only `--analysis-dir` inputs to a fresh Stage07 run.

The dependency extra is now `stage07` (`uv sync --extra stage07`). Default model location is `models/stage07`; pass `--model-dir models/stage06` to reuse the existing cache. Both model directories are ignored by Git. No model download is necessary for inspection or tests.

## Environment and real audio models

Use the existing Python/uv environment, FFmpeg/FFprobe and one optional runtime:

```sh
uv --no-cache pip install --python .venv/bin/python 'transformers>=4.51,<5'
```

The pilot used Transformers 4.57.6 and existing PyTorch on CPU. Checkpoints are
already cached under git-ignored `models/stage06/`; the CLI examples below reuse
that cache explicitly. No download is needed for this migration. For a new
installation, use `models/stage07` below and omit the legacy `--model-dir` override:

```python
from pathlib import Path
from urllib.request import urlretrieve
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

root = Path("models/stage07")
root.mkdir(parents=True, exist_ok=True)
vad = root / "silero_vad.jit"
if not vad.exists():
    urlretrieve("https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.jit", vad)
for cls in (Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification):
    cls.from_pretrained("superb/wav2vec2-base-superb-er", cache_dir=str(root / "huggingface"))
```

Downloading checkpoints sends no project audio/video/text. Inference uses
`local_files_only=True`, with no network lookup. Silero JIT processes real 16kHz
waveform in 32ms frames with a 0.5 speech threshold. Original SRT cue timing
bounds utterance proposals; VAD support excludes silence. This is approximate
localisation, not forced alignment, source separation or verified diarization.
Stage02 speaker hints remain unverified; mixed speakers stay Unknown.

The [SUPERB checkpoint](https://huggingface.co/superb/wav2vec2-base-superb-er)
only supports Neutral/Happiness/Anger/Sadness. All actual labels and softmax
scores are preserved; scores are uncalibrated and film-domain accuracy is not
established. There is no valence/arousal or pitch/tremor output. RMS is only a
descriptive waveform measurement. No subtitle text is passed into SER.

## CLI

```sh
uv --no-cache run --no-sync python -m oscardp.stage07 inspect
uv --no-cache run --no-sync python -m oscardp.stage07 prepare \
  --output-dir reports/stage07/tt12300742/new_preparation \
  --model-dir models/stage06
```

`prepare` extracts continuous original-sound review video, 16kHz WAV, silent
video and timestamped 2 FPS contact sheets with burned-in captions masked in
the bottom 22 percent. The assistant must actually inspect these sheets and the
source text to author new proposals. No mock or automatic stand-in is used.
The pilot inspected all 230 regular samples and an additional tail frame.

For an existing local preparation, assemble and check the real saved analysis:

```sh
uv --no-cache run --no-sync python -m oscardp.stage07 run --prepared \
  --analysis-dir reports/stage06/tt12300742/pilot_001/assistant_analysis \
  --output-dir reports/stage07/tt12300742/new_preparation
```

Use --prepared only for a new, unfinished Stage07 preparation with matching saved analysis; historical Stage06 reports are read-only and completed results are refused.
To reproduce local media/audio inference and replay the saved assistant analysis:

```sh
uv --no-cache run --no-sync python -m oscardp.stage07 run \
  --analysis-dir reports/stage06/tt12300742/pilot_001/assistant_analysis \
  --output-dir reports/stage07/tt12300742/pilot_001 \
  --model-dir models/stage06
```

This reruns genuine local VAD/SER and replays saved interactive judgments.
It **does not** automatically rerun this conversation's LLM/VLM cognition.
No API credentials are needed. An exact backend API model ID is not asserted.
For new interpretations, supply newly inspected, genuinely authored analysis.
Optional arguments include `--pilot-input`, `--start`, `--end`, `--video-fps`,
`--model-dir`, and a compatible Wav2Vec2 `--ser-model`. Alternate time ranges
need correspondingly reauthored proposals; out-of-range times/IDs are refused.

The analysis folder contains visual_affect.json, narrative_affect.json,
visual_identity_map.json, ablation_A.json, ablation_B.json, affect_states.json,
relation_assessments.json, acting_annotations.json and comparison_abc.json.
`overlap_candidates.json` records the numeric Python matching used before the
assistant's event-by-event semantic judgments. It is not model prediction.

## Evidence restrictions and limits

Visual analysis uses only sampled visible behaviour for its affect proposals,
anonymous person IDs, explicit visible intervals and separate inferred affect.
A later appearance-only mapping to Stage04 character candidates is unverified.
Audio classification uses real waveform only. Narrative analysis uses Stage02
text cues/dialogue and Stage04 context, without claiming observed acting.

A uses only narrative evidence; B only audio/video and identity metadata;
C fuses the three branches before seeing Stage05 event links. A/B results were
saved before C. Python checks nonoverlapping per-character state times,
evidence IDs, candidate compatibility, modality restrictions and positive
half-open temporal overlap. The assistant assessed each of 81 candidate links.
Unknown identities force unresolved relations. Earlier numeric arrays and
algorithm_candidate/human_verified authority are never edited.

This is source-separated reasoning **within one interactive conversation**.
The assistant had prior source-context/SER-label exposure and initially saw
burned-in captions in three preview sheets before masking and re-inspecting
all sheets. It cannot claim independent context-blind model sessions or a clean
causal A/B/C ablation. These limits are retained in method.json, REVIEW.md and
comparison_abc.md. A/B/C conclusions do not establish C's superiority.

Observation coverage is computed separately for VAD-supported audio, sampled
visual evidence, narrative support and missing AV evidence. Narrative continuity
never substitutes for visible acting. State transitions can concern outward
style/strategy or uncertainty, rather than a proven categorical emotion switch.
Mouth AUs are not residual nonverbal actions. Head/gaze remain camera-relative;
there is no head–body disentanglement, verified gaze target, or emotion causality.

Existing output directories and completed result files are refused. During an
explicit --prepared completion, the preliminary review is retained as
LOCAL_REVIEW.md and successful input/audio/media files remain intact. All
required JSONs are checked in memory before final assembly. No source datasets
or prior reports are renamed/deleted/overwritten.

`review_video.mp4` retains the original soundtrack. Load
`review_video_states.srt` to see global-time labels, current proposed states
and up to five active event IDs (the JSON retains all). SRT playback times must
be clip-relative; every annotation JSON remains movie-global. Add the selected
start to player time. Inspect REVIEW.md and comparison_abc.md before using
any proposed state or interpretation.

```sh
uv --no-cache run --no-sync python -m pytest tests/test_stage07.py
```

The final review_video_annotated.mp4 adds a right-side state/event panel, including current AV evidence support, without covering the movie frame. It copies the review clip audio stream. The clean review_video.mp4 remains available.

## Gaze-grounded run · pilot_001 (seq_006)

`--gaze-labels` adds human Stage06.3 gaze labels (`gaze_labels.json`) to `stage07_input.json` as
`stage06_3_gaze_references`, with the file's SHA-256. Acting annotations in C may then cite gaze segments
as `gaze` observations; each cited segment must be the annotated character's own and overlap the observation.
A/B ablations cannot use gaze. Without `--gaze-labels` the legacy behaviour is unchanged.

`reports/stage07/tt12300742/analysis_001/` reuses the legacy visual, narrative, state, relation and A/B/C files
unchanged (hashes in `provenance.json`). Only `acting_annotations.json` is new: 14 annotations, one per beat,
that align the gaze labels with subtitle timing. They are assistant-authored proposals; the gaze labels are the
only human-verified input.

```sh
labels=reports/stage06_3/tt12300742/seq_006/labels_001/gaze_labels.json
uv --no-cache run --no-sync python -m oscardp.stage07 prepare --output-dir reports/stage07/tt12300742/pilot_001 \
  --model-dir models/stage06 --gaze-labels "$labels"
uv --no-cache run --no-sync python -m oscardp.stage07 run --prepared --output-dir reports/stage07/tt12300742/pilot_001 \
  --analysis-dir reports/stage07/tt12300742/analysis_001 --model-dir models/stage06 --gaze-labels "$labels"
```

## Face and head evidence · face_head_002

`python -m oscardp.stage07.face_head` turns Stage06.2 per-frame OpenFace output into speech-gated AU episodes and
non-gaze head movements. Outputs are machine evidence (`human_verified=false`).

| Step | Rule |
| --- | --- |
| Speech state per frame | `speaking`: own Stage02 cue and VAD voice; `uncertain`: voice under an `Unknown` cue; else `silent`. ±0.2 s margin |
| Reliable tracks | face ≥150 px, median \|yaw\| ≤35°, OpenFace success ≥90 %. Others are listed but not used |
| Head movement | Only inside human gaze HOLDs, excluding each MOVE and 0.75 s after landing. Excursions from a ±1 s rolling median, ≥ max(3°, 3 × the track's silent jitter): nod (pitch, 0.2–1.0 s, returns), shake (≥2 alternating yaw excursions in 1.5 s), tilt (roll ≥0.3 s), beat (<0.4 s), turn, pitch_shift; HOLD-level posture offsets |
| Eye–head | Per human MOVE: head turn from before the MOVE to 0.75 s after landing; `eyes_only` (<3°), `head_done_at_landing` (≥90 %) or `head_still_moving` |
| AU episodes | Per track and speech state: median and robust SD. Rise ≥ max(0.5, 3 SD) for ≥0.2 s. Upper face in all states; mouth AUs (10/12/14/15/17/20/23) need ≥0.3 s during own speech; AU25/26 are ignored during own speech; mouth AUs ignored under `uncertain` |
| Checks | AU–speech-energy correlation (all vs silent frames); jaw check where 68-point landmarks exist: OpenFace pitch vs a nose-below-eye-line proxy and AU26 |

Head components that overlap in time on different axes are one movement (e.g. `nod+tilt`); a fast component inside
a larger gesture is not counted as a separate beat. `semantic_candidate` marks nod/shake/tilt, the movements that can
carry meaning; beats are speaking style and are not interpreted.

Seq_006 results (`face_head_002/summary.md`):
- Michelle's head moves 11.3°/s while speaking vs 4.1°/s silent inside gaze HOLDs (jitter 0.12°).
- Of 18 gaze shifts with head data, the head turned a median 3.9°: 6 eyes only, 6 head done at landing, 6 still moving.
- Short head movements during speech are not locked to energy peaks (30 % vs 34 % chance).
- AU25 follows speech energy only while speaking; AU26 is weak. Teddy's OpenFace pitch follows AU26 in shot 214
  while rigid points do not, so pitch movements during speech are flagged unless checked.
- 22 head movements on reliable tracks, 14 semantic candidates.

Stage07 `--face-head` adds these as `au` and `head` observations for C only. Assembly derives `shot_ids` for every
annotation and observation from Stage02 Shot times (overlaps under 0.05 s are ignored: millisecond rounding and the
one-frame corrected cuts). The annotated video panel shows the current Shot, active annotation IDs and human gaze.
## Acting interpretation · analysis_003

Annotations follow [the interpretation prompt](prompts/stage07_acting_interpretation_prompt_v1.md). Each beat names the
character's own Stage04.2 objective (`objective_refs`) and a `tactic`; semantic head movements get
`head_gesture_readings`. Assembly checks both when `interpretation_input.json` is present. Superseded by v2 below.

```sh
s=reports/stage07/tt12300742
uv --no-cache run --no-sync python -m oscardp.stage07.interpretation_input --run $s/pilot_006 \
  --movie-dir /media/sdu/SiyaoDu/datasets/oscar_movie_analysis/tt12300742 --sequence-id seq_006 \
  --reuse $s/analysis_002 --output-dir $s/analysis_003
# the LLM writes $s/analysis_003/acting_annotations.json from the prompt
uv --no-cache run --no-sync python -m oscardp.stage07 run --prepared --output-dir $s/pilot_006 \
  --analysis-dir $s/analysis_003 --model-dir models/stage06 \
  --gaze-labels reports/stage06_3/tt12300742/seq_006/labels_001/gaze_labels.json \
  --face-head $s/face_head_002/face_head_evidence.json
uv --no-cache run --no-sync python -m oscardp.stage07.review_sheet --run $s/pilot_006 --output-dir $s/review_006
```

Review of v1 (`review_006`, 15 beats): 4 agree, 9 partly, 2 disagree. Gaze-grounded readings held. The rejected
parts came from AU episodes (blinks read as lid tightening, mouth AUs during speech read as tension or threat) and
from analyst knowledge given to a character (that Don is the weakest captor).

## Gaze statistics · gaze_stats_001

`python -m oscardp.stage07.gaze_stats` summarises the human gaze labels by role: `speaking` (own voiced cue),
`listening` (another character voiced), `silence`, `uncertain`. Two-person events need two labelled characters in
one shot: mutual gaze, joint attention on a third person, and following (turning to the person another character
landed on within 2 s). Rates from under 10 s of labels are unstable.

| Result (seq_006) | Value |
| --- | --- |
| Michelle speaking (69.8 s) | Teddy 79 %, Don 12 %, away 2 %; 20.6 shifts/min |
| Teddy speaking (5.6 s) vs listening (24.0 s) | away 48 % vs 22 %; on Michelle 40 % vs 58 % |
| Don (7.1 s, shot 216 only) | never on a person (unfocused) |
| Shot 222 (only two-person shot) | mutual gaze 10.1 of 17.9 s; joint attention on Don 2.25 s; Teddy turns to Don first, Michelle follows 0.92 s later |

The reviewer explains Teddy's Don look as shared attention drawn by Michelle. Within 222 the labels give the
opposite order; the reviewer notes that Michelle's 8 s hold on Teddy may hide Don looks.

## Face and head evidence v2 · face_head_004

| Change | Rule |
| --- | --- |
| Eye-region AU mask | AU05/06/07/09 skip frames in labelled MOVEs, BLINKs, closed eyes and DOWN/UP holds, ±0.3 s; the baseline skips them too |
| Head style per line | For each own spoken cue on a reliable track: median head speed / the track's silent median, and the movement types inside it |

Eye-region AU episodes on reliable tracks fall from 22 to 14; other AUs and all head movements are unchanged.
`face_head_003` (±0.1 s, no vertical gaze) is superseded: new episodes appeared just after its mask edges.
The mask comes from the seq_006 review and is not tested on other sequences.

## Acting interpretation v2 · analysis_004

[Prompt v2](prompts/stage07_acting_interpretation_prompt_v2.md): AU episodes are hints and never name emotions;
characters know only what they can see and hear; listener looks at a third person are checked against gaze relations;
head movement during speech is described per line as style, and only isolated nods, shakes and tilts get readings.

The packet adds `gaze_relations`, `utterance_head_style` and `review_feedback` (filled rows of an earlier review).
A reviewer's note is a `review` observation citing `review:<earlier annotation_id>`; assembly checks the character
and time. v2 keeps v1's beat IDs and times, so the sheets compare row by row; `previous_review` shows the v1 verdict.
The author had read `review_006`, so v2 is a revision, not an independent test. Result: 15 beats, 8 head readings.

```sh
s=reports/stage07/tt12300742
labels=reports/stage06_3/tt12300742/seq_006/labels_001/gaze_labels.json
uv --no-cache run --no-sync python -m oscardp.stage07.gaze_stats --gaze-labels $labels --stage07-run $s/pilot_001 \
  --output-dir $s/gaze_stats_001
uv --no-cache run --no-sync python -m oscardp.stage07.face_head --full-sequence \
  reports/stage06_2/tt12300742/seq_006/full_sequence_001 \
  --track-mapping reports/stage06_3/tt12300742/seq_006/pilot_003/character_track_mapping.json \
  --gaze-labels $labels --stage07-run $s/pilot_001 \
  --landmarks reports/stage05_4/tt12300742/pilot_001/frame_features.parquet --output-dir $s/face_head_004
uv --no-cache run --no-sync python -m oscardp.stage07 prepare --output-dir $s/pilot_007 --model-dir models/stage06 \
  --gaze-labels $labels --face-head $s/face_head_004/face_head_evidence.json
uv --no-cache run --no-sync python -m oscardp.stage07.interpretation_input --run $s/pilot_007 \
  --movie-dir /media/sdu/SiyaoDu/datasets/oscar_movie_analysis/tt12300742 --sequence-id seq_006 \
  --reuse $s/analysis_003 --gaze-stats $s/gaze_stats_001/gaze_stats.json --review $s/review_006 \
  --output-dir $s/analysis_004
# the LLM writes $s/analysis_004/acting_annotations.json from prompt v2
uv --no-cache run --no-sync python -m oscardp.stage07 run --prepared --output-dir $s/pilot_007 \
  --analysis-dir $s/analysis_004 --model-dir models/stage06 --gaze-labels $labels \
  --face-head $s/face_head_004/face_head_evidence.json
uv --no-cache run --no-sync python -m oscardp.stage07.review_sheet --run $s/pilot_007 --output-dir $s/review_007 \
  --previous-review $s/review_006
```

## Pixel checks · flow_check_001, geometry_check_001, marked_windows_001, wrinkle_check_001

Four explorations (scripts kept with the reports) ask whether facial signals the reviewer saw, but OpenFace AU
missed, are in the pixels. `flow_check_001` uses landmark-aligned local optical flow: each region's flow minus the
face-wide median. `geometry_check_001` uses OpenFace's 3D landmarks rotated into the head frame, so pose does not
move the measure. `wrinkle_check_001` measures forehead texture. `marked_windows_001` tests windows the reviewer marked afterwards, against silent frames (by audio
energy, since voice activity merges short pauses). Upper-face regions are compared with all frames of the track outside the window; mouth and nose
regions only with frames of the same speech state. Labelled gaze shifts and blinks are excluded. Robust z ≥ 3 is a
signal; this criterion was fixed before the first run.

| Case | Result |
| --- | --- |
| 211 blink at gaze shift | Flow: upper-lid motion 14 px and 7 px at the two shifts (noise SD 0.12 px); OpenFace AU45 = 0 |
| 213 lips pressed (held) | Flow cannot see a held state. Geometry: the only lips-closed shot; upper vermilion 4.0 vs 5.1 mm in the one other closed-mouth shot. Supportive, not conclusive |
| 217 brow raise with a nod, "pout" | Landmark distances fail in both directions. The head-frame "pose removal" read a head raise (1474.26–1474.93) as a 3.8 mm brow raise, a false positive, and hid the reviewer's raise made while the head went down (1475.43–1476.02). Forehead wrinkle texture (vertical/horizontal gradient ratio) finds the reviewer's raise (z 4.3) and nothing in the head raise; it is uncorrelated with pitch (r 0.07) and matches OpenFace AU02 where the head is still. The marked "pout" is the mouth closing after the first word of the line |
| 220 upper lip raise (silent) | In the marked window: mouth corners z 3.5, lips and nose wings z 2.7, peaking within 0.13 s (≈ 0.2 mm); the blind scan had flagged 1494.87. OpenFace AU10 and landmark geometry see nothing |
| 221 smile during speech | Mouth-corner flow weak (z 2.3–2.8, against other speaking frames); no cheek raise (AU6), which fits a feigned smile |

Faces are 228–292 px between the eyes (1 mm ≈ 3.6–4.6 px), so resolution is not the limit. Eyelid events, a brow
raise (as wrinkles) and a ≈ 0.2 mm upper-lip raise are in the data, and the AU regressor misses them. OpenFace's 3D
landmarks do not separate pitch from brow height. OpenFace depth is too noisy
for lip protrusion. Expressions during speech need separating from articulation. The flow scoring was revised once, after the first pass showed head turns moving every region.

### Pixel3DMM pilot · reports/stage05_pixel3dmm/tt12300742/pilot_001

A dense FLAME fit (Pixel3DMM, run outside the repo in its own conda environment; setup and provenance in the
report) on shot 217. Brow height on the expression-only mesh, head pitch from the fitted rotations:

| Measure | 217 brow raise with head down | 217 head raise |
| --- | --- | --- |
| OpenFace head-frame landmarks, raw / pitch-corrected | 1.3 / 3.2 | 7.1 / 10.5 (false raise) |
| Pixel3DMM expression-only, raw / pitch-corrected | 0.8 / **4.6** | 0.1 / 1.1 |
| Forehead wrinkle texture | 4.3 | −0.4 |

Pixel3DMM agrees with OpenFace on pitch timing (r 0.95) but recovers larger rotations, and never turns the head raise
into a brow raise. Its expression code still absorbs some pitch (−0.11 mm/°), so the reviewer's raise appears only
after a linear pitch correction, which assumes that brow–pitch co-variation in the shot is leakage.

## Timeline figures · figures_002

`python -m oscardp.stage07.timeline_figure` draws `timeline.png/pdf` (shots, dialogue, human gaze, machine head and AU
hints, beats with the earlier review verdict) and three seq_006 close-ups: 215 (eyes land on Don before she names
him), 221 (raw AU12 for the smile the reviewer saw, under the episode threshold), 222 (gaze following and joint
attention). Colours follow characters. The close-ups come from `--cases` (a JSON in `reports/`, copied into the
output), because their labels quote dialogue; figures stay in `reports/` for the same reason. `figures_001` is an
identical earlier render made before the cases moved out of the code.

```sh
uv --no-cache run --no-sync python -m oscardp.stage07.timeline_figure --run $s/pilot_007 --gaze-labels $labels \
  --face-head $s/face_head_004/face_head_evidence.json --gaze-stats $s/gaze_stats_001/gaze_stats.json \
  --review $s/review_006 --cases $s/figure_cases_seq_006.json --output-dir $s/figures_002
```

## Head-motion decomposition · head_motion_001

`python -m oscardp.stage07.head_motion` classifies every head movement of every track, with no human labels as input.
Head pose is FLAME (Stage05) where the track has a fit, otherwise OpenFace. Movements are found as in `face_head`, but
over the whole track. Each movement goes to the first class it fits:

| Class | Rule |
| --- | --- |
| Gaze-driven | Overlaps a Stage06.3 v2 gaze shift of the same person (0.2 s before it to 0.75 s after landing) and does not turn against it |
| Speech beat | During own speech, shorter than 0.4 s, peak within 0.1 s of a prominent syllable: a stressed vowel of a content word, loudest third of the speaker's |
| Gesture | Nod, shake or tilt |
| Other | Turns, pitch shifts and short movements that fit nothing else |

Prominence is needed because all stressed vowels are too dense: two thirds of Michelle's speech time lies within
0.1 s of one. The prominent-syllable rule lowers that chance rate to 0.13.

```sh
s=reports/stage07/tt12300742; g=reports/stage06_3/tt12300742/seq_006; a=reports/stage05_audio/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage07.head_motion --targets $g/targets_001 \
  --direction reports/stage06_2/tt12300742/seq_006/direction_001 --flame reports/stage05_flame/tt12300742/seq_006/pilot_003 \
  --full-sequence reports/stage06_2/tt12300742/seq_006/full_sequence_001 --alignment $a/align_003/alignment.json \
  --audio-prepare $a/prepare_002 --labels $g/labels_001/gaze_labels.json --output-dir $s/head_motion_001
```

Bugonia seq_006: 71 movements on 20 tracks, of which 31 are gaze-driven, 2 speech beats, 26 gestures and 12 other.

- **Gaze-driven.** 23 of 31 lie near a human MOVE. Of the 45 human MOVEs, 34 have a head movement nearby, and 25 of
  those are classed gaze-driven. Eight are called gestures, mostly where Stage06 found no shift.
- **Speech beats.** Short head movements during own speech are no closer to prominent syllables than chance: 2 of 16
  against 0.13 expected. In this sequence speech shows up as faster head motion overall (`face_head` head style per
  line), not as discrete beats above the 3° threshold.
- **Gestures.** Not yet checked. 16 of the 36 rows on the review sheet (`review/head_motion_review.csv`: all gestures
  and beats, plus 8 random others) come from the wide shot 222, where head-only OpenFace pose has glitches.

## Generic articulation · articulation_002

`python -m oscardp.stage07.articulation` asks how much of the measured mouth motion a speech-driven model predicts.
ARTalk (MIT code, trained on TFHP: 588 speakers, 26.5 h of talking video) runs outside the repo
(`~/tools/artalk`, conda env `artalk`) and predicts FLAME expression and jaw at 25 fps from the sequence audio. Its
FLAME file is identical to FLAME 2020 (largest difference 3e-8). Both sources are compared as geometry: lip aperture,
mouth width, lip protrusion and jaw drop in mm, on a mean-shape FLAME mesh with no head rotation. The prediction is
deterministic and is averaged over nine style clips (`default`, `natural_0`–`7`). Only frames where the visible
character is speaking count, as given by the MFA word spans.

```sh
s=reports/stage07/tt12300742; a=reports/stage05_audio/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage07.articulation predict \
  --flame reports/stage05_flame/tt12300742/seq_006/pilot_003 --audio-prepare $a/prepare_002 \
  --output-dir $s/articulation_predict_001
uv --no-cache run --no-sync python -m oscardp.stage07.articulation compare --run $s/articulation_predict_001 \
  --alignment $a/align_003/alignment.json --output-dir $s/articulation_002
```

Bugonia seq_006, Michelle (1008 own-speech frames, 6 shots):

| Measure | r | Per shot | r, prediction shifted 3–5 s | Gain |
| --- | --- | --- | --- | --- |
| Lip aperture | 0.62 | 0.58–0.73 | −0.07 | 1.73 |
| Mouth width | 0.49 | 0.35–0.82 | −0.05 | 1.07 |
| Lip protrusion | 0.53 | 0.24–0.75 | 0.01 | 1.15 |
| Jaw drop | 0.43 | 0.56–0.74 | 0.00 | 1.24 |

- The best lag is 0.02–0.04 s. With the prediction shifted off the speech, the correlation drops to zero, so the
  match is frame by frame, not just speech against pause.
- Per-shot correlations are higher than pooled ones because each shot has its own mouth baseline.
- The gain is the actor's speaking style: Michelle opens her lips 1.7 times as far as the model's average speaker.
- The residual (`articulation_frames.parquet`) is what acting and style leave once generic articulation is removed.
- Teddy has 118 frames in two shots. His shifted controls swing by ±0.3, so his numbers are not reliable.
- `articulation_001` is the same comparison without the shifted control.

FaceFormer was meant as a second model, but its VOCASET weights on Google Drive no longer download automatically.

## Face regions and events · face_regions_001, face_events_004

`python -m oscardp.stage07.face_regions` measures face regions on every FLAME track. `python -m oscardp.stage07.face_events`
cuts events from them, adds the `head_motion` movements and checks both against the reviewer's marks. Geometry uses
68 FLAME landmarks on a mean-shape head with no head rotation, for the Pixel3DMM fits and for the ARTalk prediction
(`flame_landmarks_runner.py`, `artalk` env). They reproduce `articulation_002`'s mouth measures to 1e-5 mm.

| Measure | Definition |
| --- | --- |
| Eyelid | FLAME eyelid value, mean of both eyes; higher is more closed |
| Brow, raw | Brows (19/20/23/24) above the eye corners, mm |
| Brow, pitch-corrected | Raw minus the track's linear fit on head pitch |
| Forehead wrinkles | Mean \|Gy\| / mean \|Gx\| in a patch above the brows, on frames aligned to the track's middle frame (pixels) |
| Corner lift, upper lip, lip thickness, protrusion | mm on the mesh; during own speech also as the residual after ARTalk (per-actor lag, offset, gain) |

| Event step | Rule |
| --- | --- |
| Baseline | Rolling median ±1 s, within runs of one speech state |
| Speech | Mouth channels use the residual during own speech and the raw value outside it; frames within 0.2 s of a word edge are skipped |
| Threshold | Peak ≥ max(floor, 3 × noise), extent to half of it (as for head movements). Noise is the robust SD of the track's excursions per speech state |
| Duration | ≥ 0.2 s, mouth during speech ≥ 0.3 s; lid closures ≥ 2 frames, ≥ 0.5 s is `eyes_closed` |
| Kinds | blink, eyes_closed, lid_raise; brow_raise, brow_lower; lip_corner_raise, lip_corner_depress; upper_lip_raise; lip_press; lip_protrude |
| Wrinkles | Only where the eyes are ≥ 150 px apart; 214 is skipped because hair covers the patch (`face_regions_001/patches`) |

The marks (`reports/stage07/tt12300742/event_marks_seq_006.json`) are the reviewer's observations from `review_006`,
`marked_windows_001` and the wrinkle check, put into time windows by the assistant (word windows from MFA). A present
mark is found when an event of the matching kind lies within 0.25 s of its window.

```sh
s=reports/stage07/tt12300742; a=reports/stage05_audio/tt12300742/seq_006
uv --no-cache run --no-sync python -m oscardp.stage07.face_regions --flame reports/stage05_flame/tt12300742/seq_006/pilot_003 \
  --articulation-run $s/articulation_predict_001 --alignment $a/align_003/alignment.json --output-dir $s/face_regions_001
uv --no-cache run --no-sync python -m oscardp.stage07.face_events --regions $s/face_regions_001 --head-motion $s/head_motion_001 \
  --targets reports/stage06_3/tt12300742/seq_006/targets_001 --alignment $a/align_003/alignment.json \
  --marks $s/event_marks_seq_006.json --skip-wrinkle shot_000214_track_001 \
  --skip-wrinkle-reason "hair covers the forehead patch (face_regions_001/patches)" --output-dir $s/face_events_004
```

Bugonia seq_006 has 106 face events on 10 tracks (1.38 track-minutes, 78 review rows) and 71 head movements. Present
marks found: 9 of 14. Absent marks clean: 2 of 3.

| Mark | Result |
| --- | --- |
| 211 blink at the shift to Don | Found (eyelid z 4.3) |
| 211 blink at the return | Missed (z 1.5): the lid level steps with the gaze rather than peaking |
| 212 Teddy closes his eyes | Found, as a 0.46 s closure (just under `eyes_closed`) |
| 213 lips pressed (held) | Supported: thinnest lips of Michelle's 7 shots, 14.7 mm against 15.5–16.2 mm |
| 217 brow raise with head down | Found on pitch-corrected (z 3.9) and wrinkles (z 5.9); raw z 2.7 |
| 217 head down in the pause | Found: nods at both ends of the pause |
| 217 slight pout (reviewer unsure) | Not found (protrusion z 2.7); fits the reviewer's doubt that the mouth was closing |
| 219 slight shaking on "governor" | Weak: only a turn and a 3° beat; continuous shaking stays under 3° |
| 221 brow raise and tilt on "absolutely" | Found on raw and pitch-corrected; wrinkles z 3.0. The tilt is the roll inside a gaze-driven movement |
| 221 head motion on "for you to consider here" | Missed: no movement ≥ 3° |
| 221 slight nod on "not in charge" | Found only at the edge: a nod 0.16 s after the words |
| 221 smile on "you are" (speaking) | Missed: corner residual z 2.3 |
| 223 repeated half-blinks | Missed: no eyelid events in the whole track; the eyes are 72 px apart |
| 220 Teddy upper-lip raise | Missed: z 2.2 (about 0.2 mm in the flow check) |
| 217 head raise is not a brow raise | Clean on all three brow channels |
| 217 eyes stay open | Clean |
| 211 no disgust cluster | Raw brow reports a lowering where the head pitches (brow–pitch r −0.87 in this track); pitch-corrected and wrinkles are clean |

Brow three ways: pitch-corrected height is right in all four brow cases; raw height fails when the head pitches;
wrinkles catch the raise made with a nod but are weaker elsewhere. 8 of the 10 wrinkle events overlap a head
movement, so head turns also move the texture.

Limits:
- The marks are few and came from one reviewer. They were also used to choose the noise rule, so they are not an
  independent test.
- Smiles and lip raises during speech sit under the residual noise of generic articulation.
- FLAME eyelids do not resolve partial blinks on small faces.
- No event has been checked by a person yet: `face_events_004/review/face_events_review.csv`.

Development runs:
- `face_events_001` took noise from the excursions but kept only frames above the threshold.
- `face_events_002` took noise from frame-to-frame jitter. That jitter is 2–5 times smaller than the FLAME fit's
  wobble at event time scales, so it gave 401 events and broke every absent mark.
- `face_events_003` is the current rule without the closest-approach z.
