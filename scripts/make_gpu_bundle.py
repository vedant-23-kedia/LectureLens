"""Pack one lecture's board-reading work into a zip for a GPU notebook.

Some board reading is impractical on this machine. On the handwriting lecture
`fSBg_3qTmwI`, pix2tex took roughly ten minutes per region on the CPU, and that
lecture has 32 equation regions - about five hours, for output that was mostly
discarded. On a Colab T4 the same work is seconds per region.

Sending the whole lecture would mean uploading a 120 MB video. It is not
needed: keyframe extraction and board preprocessing already ran here, so the
notebook only has to read images that exist. This bundles the code, the config
and the *processed* board crops - about 37 MB - and leaves the video and the
raw keyframes behind.

    python scripts/make_gpu_bundle.py --id fSBg_3qTmwI

Then upload the zip to notebooks/board_reading_gpu.ipynb, run it, and unpack
what it returns with --unpack.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: Cached stages the notebook needs as input. `board_preprocess` and
#: `board_route` are what it reads; `clean`, `segment` and `transcript_route`
#: are what OCR correction and the fusion stages need, and recomputing them on
#: Colab would mean uploading the audio too.
NEEDED_JSON = ("ingest", "metadata", "keyframes", "board_preprocess",
               "board_route", "clean", "segment", "transcript_route")

#: Image directories to send. `keyframes/` is deliberately absent: those are
#: the raw frames, and preprocessing has already turned them into `boards/`.
NEEDED_DIRS = ("boards", "regions")

#: What the notebook sends back.
RESULT_JSON = ("ocr", "ocr_correct", "align", "fuse")

#: Keys in the cached JSON that hold a path to an image on disk. The cache
#: stores these as absolute paths, which is right locally and wrong the moment
#: the file is opened on another machine - a Windows path does not resolve on
#: Colab's Linux, and the stages would fail reading every board. So they are
#: rewritten to be relative to the bundle on the way out, and back to absolute
#: on the way in.
PATH_KEYS = ("path", "source_keyframe", "video_path", "video")


def rewrite_paths(data, video_id: str, to_relative: bool,
                  cache_root: Path | None = None):
    """Walk a cached stage result and rewrite its image paths in place.

    Only the *last two* components of a path are kept - the folder and the file
    name - because that is what survives the move: `boards/board_001.png` means
    the same thing on both machines, while the absolute prefix does not. A path
    that points outside the lecture's cache (the source video, which is never
    uploaded) is left alone, since nothing in these stages opens it.
    """
    if isinstance(data, list):
        return [rewrite_paths(item, video_id, to_relative, cache_root)
                for item in data]
    if not isinstance(data, dict):
        return data

    for key, value in list(data.items()):
        if key in PATH_KEYS and isinstance(value, str) and value:
            parts = value.replace("\\", "/").rstrip("/").split("/")
            if len(parts) < 2:
                continue
            folder, name = parts[-2], parts[-1]
            if folder not in NEEDED_DIRS:
                continue              # e.g. the raw video; not sent, not read
            if to_relative:
                data[key] = f"cache/{video_id}/{folder}/{name}"
            elif cache_root is not None:
                data[key] = str(cache_root / video_id / folder / name)
        else:
            data[key] = rewrite_paths(value, video_id, to_relative, cache_root)
    return data


def bundle(video_id: str, cache_root: Path, out: Path) -> Path:
    cache_dir = cache_root / video_id
    if not cache_dir.is_dir():
        raise SystemExit(f"no cache for {video_id} at {cache_dir}")

    missing = [n for n in ("board_preprocess", "board_route")
               if not (cache_dir / f"{n}.json").exists()]
    if missing:
        raise SystemExit(
            f"{video_id} has not been preprocessed yet (missing {missing}). "
            f"Run: python -m lecturelens.pipeline <source> --stages "
            f"keyframes,board_preprocess,board_route"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        # The package, so the notebook runs the same code rather than a copy
        # that drifts. __pycache__ is skipped: it is large and useless there.
        for path in (ROOT / "lecturelens").rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            archive.write(path, path.relative_to(ROOT))
            written += 1
        archive.write(ROOT / "config.yaml", "config.yaml")

        for name in NEEDED_JSON:
            source = cache_dir / f"{name}.json"
            if not source.exists():
                continue
            payload = rewrite_paths(
                json.loads(source.read_text(encoding="utf-8")),
                video_id, to_relative=True,
            )
            archive.writestr(f"cache/{video_id}/{name}.json",
                             json.dumps(payload, indent=2))
            written += 1
        for folder in NEEDED_DIRS:
            for path in (cache_dir / folder).glob("*"):
                if path.is_file():
                    archive.write(path, f"cache/{video_id}/{folder}/{path.name}")
                    written += 1

    size = out.stat().st_size / 1e6
    print(f"{out}  ({size:.1f} MB, {written} files)")
    return out


def unpack(video_id: str, cache_root: Path, results_zip: Path) -> None:
    """Put the notebook's results back into the cache, keeping a backup.

    The backup is not ceremony: these overwrite stage outputs, and if the GPU
    run produced something worse than what was here, the only way back is a
    copy made before the overwrite.
    """
    cache_dir = cache_root / video_id
    if not results_zip.exists():
        raise SystemExit(f"no results zip at {results_zip}")

    with zipfile.ZipFile(results_zip) as archive:
        names = [n for n in archive.namelist() if n.endswith(".json")]
        print(f"results contain: {', '.join(Path(n).name for n in names)}")
        for name in names:
            stem = Path(name).stem
            if stem not in RESULT_JSON:
                print(f"  skipping unexpected {name}")
                continue
            target = cache_dir / f"{stem}.json"
            if target.exists():
                backup = cache_dir / f"{stem}.before_gpu.json"
                shutil.copy2(target, backup)
                print(f"  {stem}: existing kept as {backup.name}")
            payload = rewrite_paths(
                json.loads(archive.read(name).decode("utf-8")),
                video_id, to_relative=False, cache_root=cache_root,
            )
            target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"  {stem}: written")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", required=True, help="the video id to bundle")
    parser.add_argument("--out", default=None, help="where to write the zip")
    parser.add_argument("--unpack", default=None, metavar="RESULTS_ZIP",
                        help="put a results zip from the notebook back")
    args = parser.parse_args(argv)

    from lecturelens.config import load_config

    cache_root = load_config().resolve_path("paths.cache")
    if args.unpack:
        unpack(args.id, cache_root, Path(args.unpack))
        return 0

    out = Path(args.out) if args.out else ROOT / f"{args.id}_gpu_bundle.zip"
    bundle(args.id, cache_root, out)
    print("\nUpload this to notebooks/board_reading_gpu.ipynb on Colab "
          "(Runtime > Change runtime type > T4 GPU).")
    print(f"When it finishes, run:\n  python scripts/make_gpu_bundle.py "
          f"--id {args.id} --unpack {args.id}_gpu_results.zip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
