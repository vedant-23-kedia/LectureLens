"""Measure how Whisper handles a code-switched Hinglish lecture.

Most Indian educational video is not Hindi and not English but both at once:
Hindi grammar carrying English technical terms - "यह chapter में globalization
का concept". Whisper was not built for that, and its language detector does not
even see it: on the lecture this was written for it reports Hindi at p=1.00 at
every point sampled.

So the question is not "does it work" but "what does it do", and the answer
needs measuring rather than reading a sample and forming an impression. Three
things are compared on identical audio:

- **transcribe** with language=hi, the honest baseline for Hindi speech
- **transcribe** with no language pinned, letting it decide per window
- **translate**, which is what the pipeline now uses

and three things are counted:

- **Devanagari share** - how much came back in Hindi script. Translation
  should be near zero; a transcription of Hinglish lands somewhere between,
  because the English words in the speech may come back romanised or
  transliterated depending on the window.
- **technical terms kept** - the words a student actually needs. A translation
  that renders "globalisation" as "worldization" is fluent and useless.
- **length** - a collapsed or repeating output is shorter or far longer than
  the speech warrants, and both are failure modes Whisper has on hard audio.

    python scripts/hinglish_experiment.py VIDEO_ID --at 60,240,420
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: Words this chapter cannot be revised without. Chosen before looking at any
#: output, so the measure is not fitted to the result.
TECHNICAL_TERMS = (
    "globalisation", "globalization", "multinational", "mnc", "investment",
    "foreign", "trade", "liberalisation", "liberalization", "wto",
    "technology", "market", "export", "import", "company",
)

DEV_LO, DEV_HI = "ऀ", "ॿ"


def devanagari_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if DEV_LO <= c <= DEV_HI) / len(letters)


def terms_kept(text: str) -> list[str]:
    lowered = text.lower()
    return sorted({t for t in TECHNICAL_TERMS if t in lowered})


def run(model, audio, *, task: str, language: str | None) -> dict:
    segments, info = model.transcribe(
        audio, beam_size=5, language=language, task=task,
        vad_filter=True, condition_on_previous_text=False,
    )
    text = " ".join(s.text for s in segments).strip()
    return {
        "task": task,
        "language_asked": language,
        "language_detected": getattr(info, "language", None),
        "characters": len(text),
        "devanagari_share": round(devanagari_share(text), 3),
        "terms_kept": terms_kept(text),
        "text": text,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video_id")
    parser.add_argument("--at", default="60,240,420")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="small")
    parser.add_argument("--out", default="evaluation/results/hinglish.json")
    args = parser.parse_args(argv)

    from faster_whisper import WhisperModel

    from lecturelens.config import load_config
    from lecturelens.experts.speech import _expose_torch_cuda_libraries
    from lecturelens.ingestion.youtube import download_audio
    from lecturelens.media import decode_audio

    config = load_config()
    raw = config.resolve_path("paths.raw")
    audio_path = raw / f"{args.video_id}.wav"
    if not audio_path.exists():
        print(f"downloading audio for {args.video_id} ...")
        audio_path = download_audio(
            f"https://www.youtube.com/watch?v={args.video_id}", raw)

    audio = decode_audio(audio_path)
    _expose_torch_cuda_libraries()
    try:
        model = WhisperModel(args.model, device=args.device,
                             compute_type="float16")
    except Exception as exc:                               # noqa: BLE001
        print(f"(cuda unavailable: {exc}; using cpu)")
        model = WhisperModel(args.model, device="cpu", compute_type="int8")

    rate = 16000
    points = [int(x) for x in args.at.split(",")]
    results = []
    for point in points:
        chunk = audio[point * rate:(point + args.seconds) * rate]
        if chunk.size < rate:
            continue
        print(f"\n=== {point // 60}:{point % 60:02d} "
              f"({args.seconds}s) ===")
        for task, language in (("transcribe", "hi"),
                               ("transcribe", None),
                               ("translate", None)):
            row = run(model, chunk, task=task, language=language)
            row["at"] = point
            results.append(row)
            label = f"{task}({language or 'auto'})"
            print(f"  {label:20} dev={row['devanagari_share']:.2f} "
                  f"chars={row['characters']:5d} "
                  f"terms={len(row['terms_kept'])}")
            print(f"      {row['text'][:150]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
