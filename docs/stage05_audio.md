# Stage05 audio measurement

`python -m oscardp.stage05.audio` gives word and phone timing for one selected sequence. Subtitles condense and
rephrase speech, so a verbatim transcript is checked by a person before alignment. Whisper (conda env `asr`) and the
Montreal Forced Aligner (env `mfa`, models `english_us_arpa`) run outside the repo under a memory cap.

| Step | Command | Output |
| --- | --- | --- |
| Prepare | `prepare --stage07-run <run> --video <movie> --output-dir <dir>` | 16 kHz sequence audio; Whisper large-v3 words with times; `transcript_review.csv` with one row per Stage02 cue. Whisper words go to the cue containing their midpoint, else the nearest cue within 0.25 s |
| Review | the person edits `verified_text` and marks `checked=YES` | verbatim text: repeated words kept, partial words dropped, numbers as words |
| Align | `align --review <csv> --output-dir <dir>` | checked cues merged into speaker turns (same speaker, gap < 1 s); each turn cut with 0.25 s padding and aligned by MFA; `alignment.json` with words and ARPAbet phones in movie seconds and the cue each falls in |

For the aligner only (the review sheet is not changed), `align` spells digits as words, rejoins hyphenated words Whisper splits (`well -known`) and spells acronyms letter by letter (`CIA` → `C I A`); it lists the cues it normalised. Words missing from the dictionary get pronunciations from the MFA G2P model `english_us_arpa`. It reports how many phones are still `spn`.

## Bugonia seq_006

- **Prepare** (`reports/stage05_audio/tt12300742/seq_006/prepare_002`): 44 cues, 295 Whisper words.
  - 24 cues match the subtitle word for word.
  - The rest differ at cue edges, where a word sits in the neighbouring cue, or in content: stutters the subtitles
    keep, a contraction, a missing opening word, and an interruption lost in overlapping speech (369–371).
- **Smoke test.** MFA aligned three merged cues; startup takes about 2–3 min.
- **Review.** All 44 cues checked; the reviewer kept Whisper's wording.
- **Alignment** (`align_003`, current): 10 speaker turns, 298 words, 1093 phones, no unknown words; median offset
  from Whisper word times about 0.1 s, with no drift across a 73 s turn. `align_001` (no G2P) and `align_002` (an acronym read
  as a word) are kept.
- **Limit.** Turns are cut with 0.25 s padding, so audio where two speakers' cues touch can be aligned twice.

`prepare_001` used an earlier word-to-cue rule that moved each cue's first word into the previous cue.
