"""Check what language a YouTube lecture is actually spoken in.

The caption track does not answer this. Indian educational videos routinely
carry human-written English captions over Hindi speech, so a caption-language
check passes while the audio - the thing this pipeline actually transcribes -
is Hindi. `small.en` then forces it into English and emits confident nonsense
("Rama Narayan Tevari, Johudek indentured labourer, zaraunki's testimony
kosunne"), which poisons every downstream stage and any score computed from
them. Nothing fails loudly.

So this downloads a few short sections of the audio and asks multilingual
Whisper what it is hearing. Sections rather than the whole file because a
30-second sample is enough to identify a language, and a 2-hour download is
not worth it to reject a video.

Several points are sampled, not one: a lecture can open with an English
greeting and continue in Hindi, which is exactly how the first attempt slipped
through.

    python scripts/check_lecture_language.py VIDEO_ID [VIDEO_ID ...]
    python scripts/check_lecture_language.py --at 60,300,900 VIDEO_ID
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: Where in the lecture to listen, in seconds. Early, middle and late.
DEFAULT_POINTS = (90, 420, 900)
SAMPLE_SECONDS = 30


def fetch_sections(video_id: str, points, out_dir: Path) -> list[Path]:
    """Download a few short audio sections with yt-dlp."""
    files: list[Path] = []
    for point in points:
        target = out_dir / f"{video_id}_{point}.m4a"
        span = f"*{point}-{point + SAMPLE_SECONDS}"
        # Cutting a section is an ffmpeg job, and yt-dlp looks for ffmpeg on
        # PATH. The project ships its own through static_ffmpeg, which is not
        # on PATH, so without this every download fails with "ffmpeg is not
        # installed" on a machine that plainly has it.
        ffmpeg_flags: list[str] = []
        try:
            from lecturelens.media import ffmpeg_path

            binary = ffmpeg_path()
            if binary:
                ffmpeg_flags = ["--ffmpeg-location", str(Path(binary).parent)]
        except Exception:                                  # noqa: BLE001
            pass

        command = [
            sys.executable, "-m", "yt_dlp", "-q", "--no-warnings",
            "-f", "bestaudio", "--download-sections", span,
            "--force-keyframes-at-cuts", *ffmpeg_flags,
            "-o", str(target), f"https://www.youtube.com/watch?v={video_id}",
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=180)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
        found = list(out_dir.glob(f"{video_id}_{point}.*"))
        if found:
            files.append(found[0])
    return files


def detect(files: list[Path], model) -> list[tuple[str, float]]:
    from lecturelens.media import decode_audio

    out = []
    for path in files:
        try:
            audio = decode_audio(path)
        except Exception:                                  # noqa: BLE001
            continue
        if audio.size < 16000:
            continue
        _segments, info = model.transcribe(audio, beam_size=1)
        out.append((info.language, float(info.language_probability)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video_ids", nargs="+")
    parser.add_argument("--at", default=None,
                        help="comma-separated seconds to sample")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", default=None, help="write results here")
    args = parser.parse_args(argv)

    points = ([int(x) for x in args.at.split(",")] if args.at
              else list(DEFAULT_POINTS))

    from faster_whisper import WhisperModel

    from lecturelens.experts.speech import _expose_torch_cuda_libraries

    _expose_torch_cuda_libraries()
    try:
        model = WhisperModel("small", device=args.device, compute_type="float16")
    except Exception as exc:                               # noqa: BLE001
        print(f"(cuda unavailable: {exc}; using cpu)", file=sys.stderr)
        model = WhisperModel("small", device="cpu", compute_type="int8")

    results = {}
    for video_id in args.video_ids:
        work = Path(tempfile.mkdtemp(prefix=f"lang_{video_id}_"))
        try:
            files = fetch_sections(video_id, points, work)
            if not files:
                print(f"{video_id}  could not fetch audio")
                results[video_id] = {"verdict": "unfetchable"}
                continue
            found = detect(files, model)
            if not found:
                print(f"{video_id}  no decodable audio")
                results[video_id] = {"verdict": "undecodable"}
                continue

            english = sum(1 for lang, _ in found if lang == "en")
            languages = ", ".join(f"{lang}({p:.2f})" for lang, p in found)
            verdict = ("ENGLISH" if english == len(found)
                       else "MIXED" if english else "NOT ENGLISH")
            print(f"{video_id}  {verdict:12} {english}/{len(found)} samples en"
                  f"   [{languages}]")
            results[video_id] = {
                "verdict": verdict,
                "samples": [{"language": lang, "probability": p}
                            for lang, p in found],
            }
        finally:
            shutil.rmtree(work, ignore_errors=True)

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2),
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
