"""Stage05 audio measurement for one selected sequence: verbatim transcript, then word and phone alignment.

Subtitles condense and rephrase speech, so they are not used as the alignment transcript.

- `prepare`: cut the sequence audio from the source movie (16 kHz mono), transcribe it with Whisper (external conda
  env) with word timestamps, and write `transcript_review.csv`: one row per Stage02 cue with the subtitle, the Whisper
  words inside the cue, a pre-filled `verified_text` and an empty `checked` column for the reviewer.
- `align`: rows the reviewer marked `checked=YES` are merged into speaker turns (same speaker, gap under 1 s), because
  subtitle cue edges are not word edges; each turn is cut (with padding) and aligned with the Montreal Forced Aligner
  (external conda env). Words and phones are written in movie seconds to `alignment.json`, with the cue each falls in.

External tools run under a memory cap. Outputs go to new directories; nothing here edits Stage02.
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

VERSION = "stage05.audio.v1"
SAMPLE_RATE = 16000
CUE_PAD_S = 0.25  # audio kept around each utterance so word edges are not cut
TURN_GAP_S = 1.0  # consecutive checked cues of one speaker closer than this are aligned as one utterance
WHISPER_SCRIPT = '''
import json, sys, whisper
model = whisper.load_model(sys.argv[2], device="cuda")
result = model.transcribe(sys.argv[1], language="en", word_timestamps=True, condition_on_previous_text=False,
                          temperature=0.0)
words = [{"word": w["word"].strip(), "start": w["start"], "end": w["end"], "probability": w.get("probability")}
         for s in result["segments"] for w in s.get("words", [])]
json.dump({"text": result["text"], "words": words}, open(sys.argv[3], "w"), indent=1)
'''
REVIEW_COLUMNS = ("cue_id", "speaker", "start_s", "end_s", "subtitle_text", "whisper_text", "verified_text", "checked",
                  "notes")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def capped(cmd, memory_max):
    return ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={memory_max}", "-p", "MemorySwapMax=0",
            "nice", "-n", "19", *cmd]


def cut_audio(video, start, end, path):
    subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.6f}", "-t", f"{end - start:.6f}", "-i", str(video),
                    "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-y", str(path)],
                   check=True)


def cues_in(stage07_input):
    """Stage02 cues of the sequence as recorded in a prepared Stage07 input."""
    return [{"cue_id": f"srt_{s['srt_index']:06d}", "speaker": s["speaker_candidate"], "start": s["start"],
             "end": s["end"], "text": " ".join(s["text"].split())} for s in stage07_input["subtitles"]]


def cues_from_stage02(stage02, srt_cues, start, end):
    """SRT cues overlapping [start, end), clipped to it; speaker from Stage02 when one speaker owns the cue
    (the rule Stage07 inputs use), otherwise Unknown."""
    speakers = {}
    for shot in stage02["shots"]:
        for d in shot["dialogue"]:
            for idx in d["srt_indices"]:
                speakers.setdefault(idx, set()).add(None if d.get("voice_overlap") else d["speaker"])
    out = []
    for c in srt_cues:
        if min(end, c.end) > max(start, c.start):
            names = speakers.get(c.index, {None})
            out.append({"cue_id": f"srt_{c.index:06d}", "speaker": (next(iter(names)) if len(names) == 1 else None)
                        or "Unknown", "start": max(start, c.start), "end": min(end, c.end),
                        "text": " ".join(c.text.split())})
    return out


def sequence_input(args):
    """(movie_id, start, end, cues, source) from a Stage07 run, or from Stage02 + SRT and an explicit span."""
    if args.stage07_run:
        inp = read(args.stage07_run / "stage07_input.json")
        return inp["movie_id"], inp["start"], inp["end"], cues_in(inp), str(args.stage07_run / "stage07_input.json")
    from oscardp.stage02.srt import parse_srt
    stage02 = read(args.stage02)
    srt = args.srt or args.video.with_suffix(".srt")
    start, end = args.span
    cues = cues_from_stage02(stage02, parse_srt(srt.read_text(encoding="utf-8-sig")).cues, start, end)
    return stage02["movie_id"], start, end, cues, {"stage02": str(args.stage02), "srt": str(srt)}


def words_for_cues(cues, words, offset):
    """Assign each Whisper word (seconds from `offset`) to the cue containing its midpoint; a word between cues goes
    to the nearest cue within CUE_PAD_S."""
    out = {c["cue_id"]: [] for c in cues}
    for w in words:
        mid = offset + (w["start"] + w["end"]) / 2
        cue = next((c for c in cues if c["start"] <= mid < c["end"]), None)
        if cue is None:
            near = [c for c in cues if c["start"] - CUE_PAD_S <= mid < c["end"] + CUE_PAD_S]
            cue = min(near, key=lambda c: min(abs(mid - c["start"]), abs(mid - c["end"])), default=None)
        if cue:
            out[cue["cue_id"]].append(w["word"])
    return {k: " ".join(v) for k, v in out.items()}


ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_words(n):
    """English words for 0..9999, hyphenated as in the pronunciation dictionary ('forty-eight')."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    return number_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + number_words(n % 1000))


def for_aligner(text):
    """Digits as words (the dictionary has none; numbers above 9999 stay), Whisper's 'well -known' rejoined, and
    acronyms spelled out ('CIA' -> 'C I A'), since G2P reads them as words."""
    text = re.sub(r"\d+", lambda m: number_words(int(m.group())) if int(m.group()) < 10000 else m.group(), text)
    text = re.sub(r"\b[A-Z]{2,5}\b", lambda m: " ".join(m.group()) if m.group() not in ("I", "OK") else m.group(), text)
    return re.sub(r"\s+-(?=\w)", "-", text)


def turns(rows):
    """Merge consecutive rows of one speaker separated by less than TURN_GAP_S into utterances."""
    out = []
    for r in sorted(rows, key=lambda r: float(r["start_s"])):
        last = out[-1] if out else None
        if last and last["speaker"] == r["speaker"] and float(r["start_s"]) - last["end"] < TURN_GAP_S:
            last.update(end=max(last["end"], float(r["end_s"])), text=f"{last['text']} {r['verified_text'].strip()}")
            last["cue_ids"].append(r["cue_id"])
        else:
            out.append({"speaker": r["speaker"], "start": float(r["start_s"]), "end": float(r["end_s"]),
                        "text": r["verified_text"].strip(), "cue_ids": [r["cue_id"]]})
    for n, t in enumerate(out, 1):
        t["utterance_id"] = f"utt_{n:03d}"
    return out


def parse_textgrid(text):
    """Intervals per tier from a Praat long-format TextGrid: {tier: [(xmin, xmax, label), ...]}."""
    tiers, name = {}, None
    for block in re.split(r"\n\s*item \[\d+\]:", text)[1:]:
        name = re.search(r'name = "([^"]*)"', block).group(1)
        tiers[name] = [(float(a), float(b), lab) for a, b, lab in
                       re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', block.split("intervals:", 1)[-1])]
    return tiers


def prepare(args):
    out = args.output_dir
    if out.exists():
        raise FileExistsError(out)
    movie_id, start, end, cues, source = sequence_input(args)
    out.mkdir(parents=True)
    wav = out / "sequence.wav"
    cut_audio(args.video, start, end, wav)
    script = out / "whisper_words.py"
    script.write_text(WHISPER_SCRIPT)
    words_json = out / "whisper_words.json"
    with (out / "whisper.log").open("w") as log:
        subprocess.run(capped([str(args.conda), "run", "--no-capture-output", "-n", args.asr_env, "python", str(script),
                               str(wav), args.whisper_model, str(words_json)], args.memory_max),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    words = read(words_json)["words"]
    by_cue = words_for_cues(cues, words, start)
    with (out / "transcript_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for c in cues:
            writer.writerow({"cue_id": c["cue_id"], "speaker": c["speaker"], "start_s": f"{c['start']:.3f}",
                             "end_s": f"{c['end']:.3f}", "subtitle_text": c["text"], "whisper_text": by_cue[c["cue_id"]],
                             "verified_text": by_cue[c["cue_id"]], "checked": "", "notes": ""})
    (out / "audio_prepare.json").write_text(json.dumps({
        "schema_version": VERSION, "movie_id": movie_id, "start": start, "end": end, "video": str(args.video),
        "cue_source": source, "whisper_model": args.whisper_model,
        "cues": len(cues), "words": len(words)}, indent=1))
    print(f"{len(cues)} cues, {len(words)} Whisper words → {out / 'transcript_review.csv'}")


def align(args):
    out = args.output_dir
    if out.exists():
        raise FileExistsError(out)
    with args.review.open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["checked"].strip().upper() == "YES" and r["verified_text"].strip()]
    if not rows:
        raise ValueError("No rows marked checked=YES with verified_text")
    spelled = [r["cue_id"] for r in rows if for_aligner(r["verified_text"]) != r["verified_text"]]
    for r in rows:  # the review sheet is not edited; text is normalised only for the aligner
        r["verified_text"] = for_aligner(r["verified_text"])
    meta = read(args.review.parent / "audio_prepare.json")
    cues = {r["cue_id"]: (float(r["start_s"]), float(r["end_s"])) for r in rows}
    corpus = out / "corpus"
    out.mkdir(parents=True)
    utterances = turns(rows)
    for u in utterances:
        speaker = re.sub(r"\W", "_", u["speaker"]) or "unknown"
        folder = corpus / speaker
        folder.mkdir(parents=True, exist_ok=True)
        u["dir"], u["offset"] = speaker, u["start"] - CUE_PAD_S
        cut_audio(meta["video"], u["offset"], u["end"] + CUE_PAD_S, folder / f"{u['utterance_id']}.wav")
        (folder / f"{u['utterance_id']}.lab").write_text(u["text"])
    aligned = out / "aligned"
    with (out / "mfa.log").open("w") as log:
        subprocess.run(capped([str(args.conda), "run", "--no-capture-output", "-n", args.mfa_env, "mfa", "align",
                               "--clean", "--g2p_model_path", args.g2p_model, str(corpus), args.dictionary,
                               args.acoustic_model, str(aligned)], args.memory_max), stdout=log, stderr=subprocess.STDOUT, check=True)
    def cue_of(t, ids):
        return next((i for i in ids if cues[i][0] <= t < cues[i][1]), None)
    result = []
    for u in utterances:
        grid = aligned / u["dir"] / f"{u['utterance_id']}.TextGrid"
        record = {k: u[k] for k in ("utterance_id", "speaker", "start", "end", "text", "cue_ids")}
        if not grid.exists():
            result.append({**record, "status": "not_aligned"})
            continue
        tiers = parse_textgrid(grid.read_text(encoding="utf-8"))
        result.append({**record, "status": "aligned", **{
            tier: [{"label": lab, "start": round(u["offset"] + a, 4), "end": round(u["offset"] + b, 4),
                    "cue_id": cue_of(u["offset"] + (a + b) / 2, u["cue_ids"])}
                   for a, b, lab in tiers.get(tier, []) if lab.strip()] for tier in ("words", "phones")}})
    done = sum(c["status"] == "aligned" for c in result)
    unknown = sum(p["label"] == "spn" for u in result for p in u.get("phones", []))  # out-of-dictionary words
    (out / "alignment.json").write_text(json.dumps({
        "schema_version": VERSION, "movie_id": meta["movie_id"], "review": str(args.review),
        "dictionary": args.dictionary, "acoustic_model": args.acoustic_model, "cue_pad_s": CUE_PAD_S,
        "g2p_model": args.g2p_model, "turn_gap_s": TURN_GAP_S, "time_basis": "movie seconds",
        "normalised_for_aligner": spelled,
        "unknown_word_phones": unknown,
        "utterances": result}, indent=1))
    shutil.rmtree(corpus)  # audio segments are re-cut from the source on demand
    print(f"{done}/{len(result)} utterances aligned, {unknown} unknown-word phones → {out / 'alignment.json'}")


def main():
    home = Path.home()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conda", type=Path, default=Path(shutil.which("conda") or home / "miniforge3/bin/conda"))
    parser.add_argument("--memory-max", default="8G")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="cut audio, run Whisper, write the transcript review sheet")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--stage07-run", type=Path, help="prepared Stage07 run (sequence span and cues)")
    src.add_argument("--stage02", type=Path, help="Stage02 JSON (cue speakers); needs --span")
    p.add_argument("--span", nargs=2, type=float, metavar=("START", "END"), help="movie seconds, with --stage02")
    p.add_argument("--srt", type=Path, help="subtitle file, default: the video path with .srt")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--asr-env", default="asr")
    p.add_argument("--whisper-model", default="large-v3")
    a = sub.add_parser("align", help="align checked transcripts with MFA")
    a.add_argument("--review", required=True, type=Path, help="filled transcript_review.csv")
    a.add_argument("--output-dir", required=True, type=Path)
    a.add_argument("--mfa-env", default="mfa")
    a.add_argument("--dictionary", default="english_us_arpa")
    a.add_argument("--acoustic-model", default="english_us_arpa")
    a.add_argument("--g2p-model", default="english_us_arpa", help="pronunciations for words not in the dictionary")
    args = parser.parse_args()
    if args.command == "prepare" and args.stage02 and not args.span:
        parser.error("--stage02 needs --span START END")
    prepare(args) if args.command == "prepare" else align(args)


if __name__ == "__main__":
    main()
