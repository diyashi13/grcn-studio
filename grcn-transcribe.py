"""GRCN local transcription helper. Uses the public faster-whisper library.
Install: python -m pip install faster-whisper
Usage: python grcn-transcribe.py video.mp4 [--no-vad] [--cpu]
No translation API is used. The JSON output is an English draft for AI review.
"""
import argparse
import json
import math
import sys
from pathlib import Path


def transcribe(source, args, device):
    from faster_whisper import WhisperModel
    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel("large-v3", device=device, compute_type=compute)
    options = dict(language=args.language, task="transcribe", beam_size=5,
                   word_timestamps=True, vad_filter=not args.no_vad,
                   initial_prompt="Formula 1, George Russell, Mercedes, qualifying, Grand Prix, tyre, pit stop, safety car, DRS, power unit.")
    if not args.no_vad:
        options["vad_parameters"] = dict(threshold=args.vad_threshold)
    segments, info = model.transcribe(str(source), **options)
    cues = []
    for seg in segments:
        text = seg.text.strip()
        if not text or not math.isfinite(seg.start) or not math.isfinite(seg.end) or seg.end <= seg.start:
            continue
        words = []
        for w in seg.words or []:
            p = float(w.probability) if w.probability is not None else None
            words.append(dict(text=w.word, start=float(w.start), end=float(w.end),
                              probability=p, lowConfidence=p is not None and p < args.low_prob))
        cues.append(dict(type="spoken", start=float(seg.start), end=float(seg.end),
                         en=text, zh="", words=words))
        print(f"{seg.start:.2f} - {seg.end:.2f}  {text}", file=sys.stderr)
    if not cues:
        raise RuntimeError("No valid speech segments were found.")
    return dict(format="grcn-transcript-v1", source=source.name, model="large-v3",
                device=device, compute_type=compute, language=info.language,
                duration=float(info.duration), vad=not args.no_vad,
                lowProbabilityThreshold=args.low_prob, cues=cues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--language", default="en")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-vad", action="store_true", help="Keep all audio; useful with loud backgrounds, but may increase false recognitions.")
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--low-prob", type=float, default=0.5)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error("Input video does not exist.")
    if not 0 < args.vad_threshold < 1 or not 0 < args.low_prob < 1:
        parser.error("Thresholds must be between 0 and 1.")
    if args.cpu:
        result = transcribe(args.video, args, "cpu")
    else:
        import ctranslate2
        try:
            gpu = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            gpu = False
        if gpu:
            try:
                result = transcribe(args.video, args, "cuda")
            except Exception as exc:
                print(f"CUDA failed; retrying CPU INT8: {exc}", file=sys.stderr)
                result = transcribe(args.video, args, "cpu")
        else:
            result = transcribe(args.video, args, "cpu")
    output = args.out or args.video.with_suffix(".grcn-transcript.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
