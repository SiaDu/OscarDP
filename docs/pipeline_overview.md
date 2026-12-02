# Oscar Acting Dataset pipeline

## Workspace and releases

The Canonical Workspace is `/media/sdu/SiyaoDu/datasets/oscar_movie_analysis`.
Each movie folder holds current Stage01/Stage02 JSON, its current SRT, shot images
and optional `stage02_curated/` history. Historical subtitles are zipped to avoid
participating in source discovery. Working revisions preserve old bytes and
provenance before promotion; they do not alter completed Frozen Releases.

Frozen snapshots live under `/media/sdu/SiyaoDu/datasets/oscardp_releases`.
Stage03 interactive GPT annotation needs only Stage01/Stage02 JSONs and accessible sampled JPGs. The user need not supply a Frozen Manifest, hashes or frame-sample metadata. Formal release packaging and the future Stage04 publication contract may independently verify the selected release ID and source hashes. The shared movie-folder layout does not authorize
downstream processing or mutable-workspace fallback. See the [migration and
future-film workflow](dataset_reorganisation.md). No new stage implementation or
change to fixed Stage02 Schema v1.0 / Prompt v1.2 is introduced here.

OscarDP links movies, narrative context, character intent, observable acting, facial and gaze behaviour, and explainable acting annotations for controllable 3D character animation research.

| Stage | Status | Output and purpose |
| --- | --- | --- |
| 01 Shot Detection | Implemented | TransNetV2 boundaries, shot times and Early/Middle/Late images |
| 02 Subtitle & Screenplay Alignment | Source Preflight v1.0 and Validator v1.1.1 implemented; manual annotations available (18 movies) | GPT-6 High annotation generation remains manual. [Preflight](stage02_preflight.md) checks Stage01/SRT/PDF before annotation. Validation separately checks source integrity, annotation consistency and completeness afterwards. [Spec](stage02_spec_v1.md) · [Original Prompt v1.0](prompts/stage02_prompt_v1.txt) · [Prompt v1.1 (archived)](prompts/stage02_prompt_v1_1.txt) · [New-film Prompt v1.2](prompts/stage02_prompt_v1_2.txt) · [Validator](stage02_validation.md) |
| 03 GPT Visual Annotation | Contract drafted; no executable pipeline | Manually inspect Early/Middle/Late frames via ChatGPT; shot-scale, camera evidence, visible people, props and visible interactions; no person/face detector or verified identity. [Spec](stage03_gpt_visual_spec_v1.md) · [Schema](schemas/stage03_gpt_visual_v1.schema.json) · [Prompt](prompts/stage03_gpt_visual_prompt_v1.md) |
| 04 Scene & Character Context | Bugonia 04/04.1/04.2/04.3 assistant-authored prototypes; not executable full-film pipeline | Stage04 scene/character context; Stage04.1 film-level profiles; Stage04.2 full-film character scene objectives; Stage04.3 LLM Sequence Candidate Selection + explicit curation/video-QC separation. [Scene Spec](stage04_scene_context_spec_v1.md) · [04.1 Prompt](prompts/stage04_1_character_profile_prompt_v1.md) · [04.2 Prompt](prompts/stage04_2_scene_objectives_prompt_v1.md) · [04.3 Prompt](prompts/stage04_3_sequence_selection_prompt_v1.md) |
| 05 Selected Performance Measurements | Selected-shot pilot available; Pixel3DMM/FLAME pilot on Bugonia shot 217 | Tracking, AU, head pose and camera-relative eye/gaze events; no confirmed target identities. FLAME runs outside the repo; pilot report in `reports/stage05_pixel3dmm/` (local only) |
| 06 Cross-shot Gaze Target Estimation | **Bugonia seq_006 and seq_012: v3 machine targets; human gaze labels stay the Stage07 input** | [Stage06.3 v3](stage06_3_gaze_target.md) casts per-frame UniGaze 3D gaze rays into a VGGT scene anchored on the wide shot (close-ups placed on the reverse-shot line) and takes the nearest head or own plate; strict time accuracy 0.762 (seq_012) and 0.752 (seq_006) against the human labels, v2 0.450 and 0.744. Unknown identities and targets retain their status |
| 07 Hierarchical Affect & Explainable Acting | **Bugonia seq_006 end to end; first human review done** | Speech-gated AU and head evidence, gaze statistics, LLM interpretation over Stage04 context (prompts v1/v2), review sheets and timeline figures. Head-motion decomposition, generic articulation (ARTalk) and FLAME face events (brow raw, pitch-corrected and as wrinkles) checked against the review marks. Historical `reports/stage06` / `models/stage06` stay unchanged. [Stage07 pilot](stage07_prototype.md) · [Legacy description](stage06_prototype.md) |

## Target pipeline (planned)

Not implemented yet; the current modules above stay authoritative until code is moved on explicit request.
Stages 01–04 are **film-level**: cheap, mostly text, run on every film. Stage04.3 selects sequences, and only those
go through the **sequence-level** stages 05–08, so their cost scales with the number of selected sequences.

| Scope | Stage | Does | Main method | Human step |
| --- | --- | --- | --- | --- |
| Film | 01 Shots | Boundaries, sampled frames | TransNetV2 | Missed-cut QC |
| Film | 02 Dialogue & screenplay | Subtitle/screenplay alignment, speaker attribution | Current Stage02 | Speaker check |
| Film | 03 Visual description | Shot scale, visible people, props | GPT | — |
| Film | 04 Narrative & selection | Profiles, scene objectives, sequence selection | LLM | Selection check |
| Sequence | 05 Measurement | **Audio:** word/phoneme forced alignment, voice activity. **Face:** tracking, identity, per-frame FLAME (expression, jaw, eyelids, eyes, head pose), texture measures; OpenFace as baseline. Continuous values only, no events | Pixel3DMM; shape shared per actor across shots, per-actor neutral calibration | Identity |
| Sequence | 06 Gaze & space | Scene reconstruction or layout, gaze rays, gaze targets, mutual gaze / joint attention / following | VGGT scene anchored on a wide shot, heads from face boxes, UniGaze 3D gaze rays, nearest target (FLAME eye rotation is unusable) | MOVE/HOLD labels score machine proposals |
| Sequence | 07 Decomposition & events | Lower face split into articulation, speaking style and acting; head split into speech beats, semantic gestures and gaze-driven turns; facial, head and blink events (temporal events move here) | Generic articulation model; region measures on the FLAME mesh; brow reported raw, pitch-corrected and as forehead wrinkle texture | Sampled event check |
| Sequence | 08 Acting interpretation | Beats, objectives, tactics, readings | LLM over Stage04 context, Stage06 relations and Stage07 events; versioned prompts | Review; second rater on a sample |
| — | 09 Release | Splits by film; permitted derived data only (no frames, audio, subtitle or screenplay text) | — | — |

IDs chain `shot_id → track_id → frame → event_id → annotation_id`. Each stage is first run on Bugonia `seq_006`
against the existing human labels before scaling.

Order: Stage05 phoneme alignment and FLAME on all reliable seq_006 tracks (done) → Stage06 v3 gaze targets, checked
against `labels_001` on seq_006 and seq_012 (done) → Stage07 decomposition and events, checked against `review_006` marks (done; events
await a sampled human check) → Stage08
interpretation v3 → more sequences and films, with double labelling for reliability. Restructuring the modules into
this layout waits for an explicit request.

Future work: actor-specific articulation models. They need more speech per actor than one sequence gives (seq_006:
Michelle 573 phones with her own FLAME fit in 6 shots, Teddy 59 in 2), so they wait until several sequences per actor
are measured.

Moves from the current layout: Stage05.5 temporal events and `stage07.face_head` go to 07; `stage07.gaze_stats`
goes to 06; acting interpretation becomes 08.

Stage01 implements shot processing. Stage02 v1.0 annotations for 18 movies were generated externally through interactive ChatGPT GPT-6 (High thinking effort), following the linked fixed specification and prompt. Annotation Generation remains manual; the implemented Deterministic Validation CLI is `python -m oscardp.stage02 validate`. It performs Structural and Source Consistency Validation, with source SHA-256 hashes and detailed reports outside the dataset, and does not evaluate screenplay semantics or actual movie visuals. It never modifies earlier outputs or original subtitles. These JSON data files and generated reports are not committed. Stages03–04.3 have limited assistant-authored prototypes; Stage05 selected-shot and the former Stage06 acting pilot have local implementations. Stage06 gaze target estimation has a sequence-scoped Stage06.3 pilot. The historical acting code runs as Stage07 with its existing algorithms. Future stages should produce separate `StageNN_<movie_id>.json` files in the same IMDb-ID movie directory and reference stable upstream IDs without modifying earlier stages. The module and tests are now `stage07`; **Legacy Compatibility** preserves old checkpoints, historical JSON keys/reports and Stage05.5/05.6 filenames (`stage06_event_preview.json`, `stage06_input_pilot.json`). New Stage07 output files are `stage07_input.json` and `stage07_prototype.json`; stable State/Event/Shot IDs do not change.


**New-film Stage02 gate:** run `uv run python -m oscardp.stage02 preflight --stage01 /path/to/Stage01_tt1234567.json --srt /path/to/tt1234567.srt --screenplay /path/to/tt1234567.pdf --report-root reports/stage02_preflight/tt1234567`. Retain its reviewed `source_preflight.json`; proceed only when `llm_annotation_allowed=true`. The order is Stage01 + SRT + Screenplay → deterministic Source Preflight → PASS / source-bound approved WARNING → manual GPT-6 High semantic annotation → Validator v1.1.1 → separately approved Curated Dataset Release. The preflight is independent of the post-annotation validator and workbook-based inventory audit. Neither performs LLM annotation or activates downstream input. The fixed Stage02 Schema remains v1.0; the spec and v1.2 prompt are unchanged.

Stage01 now uses [three-frame sampling](stage01_spec.md#three-representative-frames-sampling-policy-v1)
with independent internal sampling provenance. Existing frozen-selected movies use
the [image-only frames-upgrade command](stage01_frames_upgrade.md); their JSON,
shot IDs and boundaries remain unchanged. Future Stage03 readiness requires the
explicit `three_sample` validation profile. This Stage01 enhancement does not implement Stage03. The separate Stage03/04 design contracts are documentation only, not executable annotation pipelines. Frozen releases remain immutable.

## Stage03 throughput and shot boundary quality

Stage03 batch size is adaptive; 20 Shots was a pilot choice, **not** a required stop condition. The GPT prompt requests 50–100 Shot work chunks when practical and continuous in-request processing without repeated user “继续” messages. Each completed chunk must be checkpointed as a downloadable batch JSON; existing saved batches must be accessible to resume a later chat. Never substitute filenames/Drive metadata for actually inspected JPGs, or claim automatic background processing. Full-film coverage requires inspecting every available target Shot and validating all results.

Visually discordant Early/Middle/Late samples may identify missed dissolve/fade cuts. Follow [Shot Boundary QC v1.0](shot_boundary_qc_v1.md) and its separate [JSON Schema](schemas/shot_boundary_qc_v1.schema.json). Existing Stage01/02 IDs are frozen; do not alter valid Stage03 batches or quietly revise boundary frames. Stage05 candidate extraction uses the QC sidecar as a review signal, not a blanket exclusion criterion.
