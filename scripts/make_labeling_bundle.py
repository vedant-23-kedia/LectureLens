"""Pack the labelling tool so a teammate can run it on their own laptop.

Sharing a link to the tool running here needs this machine awake, on, and
reachable - and a Cloudflare quick tunnel turned out not to survive this
network, which blocks outbound TCP on the port it needs. A bundle has none of
those problems: it runs on the other laptop, offline, whenever they have time.

What travels is small because labelling needs almost nothing. The region tab
shows region crops and the sentence tab shows text, so the full board images,
the video, the models and the rest of the pipeline all stay behind. What is
left is about 20 MB and two dependencies, streamlit and pyyaml.

    python scripts/make_labeling_bundle.py                 # build it
    python scripts/make_labeling_bundle.py --merge their.zip   # take it back

Labels already collected travel too, so the teammate does not re-label the
crops that are done and the scarcest-first ordering starts from the real
counts rather than from zero.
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

from scripts.make_gpu_bundle import rewrite_paths            # noqa: E402

#: Cached stage results the two tabs read.
NEEDED_JSON = ("board_route", "clean", "transcript_route", "metadata")

#: Only the region crops. Whole board images are for the superseded frame tab.
NEEDED_DIRS = ("regions",)

#: The modules the app imports, and nothing else.
MODULES = ("config.py", "labeling_support.py")

#: The real package __init__ re-exports the expert interface, which drags in
#: torch, transformers and the rest - none of which the labelling tool needs
#: and none of which is in the bundle. Shipping it unchanged made the bundle
#: fail on import with ModuleNotFoundError: lecturelens.experts, so the bundle
#: gets a package marker of its own instead.
PACKAGE_INIT = '''"""A cut-down LectureLens: just enough to run the labelling tool.

The full package re-exports the expert interface, which needs torch and
transformers. Labelling needs neither, so this bundle ships only the config
loader and the labelling logic.
"""
'''

READ_ME = """# Labelling for LectureLens

Thanks for helping. This is self-contained: it does not need the rest of the
project, a GPU, or an internet connection.

## Once, to set up

Install Python 3.10 or newer from python.org if you do not have it, then in a
terminal **in this folder**:

    pip install streamlit pyyaml

## Every time

    streamlit run app/labeling_app.py

It opens in your browser.

## How to label

Press a **number key** - the label is written and the next item appears.
`u` undoes the last one. The mouse works too; the numbers are on the buttons.

The highlighted button is the current model's guess. It is often right, so
most items are one keystroke - but it is a guess, so please correct it when it
is wrong rather than accepting it. Correcting it is the entire point.

**Board regions tab** - what is in this crop?

- `printed` - typed text, like a slide
- `handwriting` - handwritten words
- `equation` - mathematics, handwritten or typed
- `diagram` - a drawing, graph or figure
- `skip` - none of the above: a marker tray, a board edge, a blank strip

**Transcript sentences tab** - what is this sentence doing?

- `definition` - states what something *is*
- `example` - a worked case or an illustration
- `derivation` - a step of maths or reasoning
- `exam_hint` - "this comes up in the exam", "remember this"
- `explanation` - ordinary explaining, the most common one
- `off_topic` - admin, greetings, "subscribe to the channel"

## What to aim for

The line under the progress bar shows how many of each label exist and puts
the scarcest first. Those scarce ones are worth the most: a class with three
examples cannot be learned at all, so filling it up changes the result far
more than another fifty of a class that already has seventy.

The queue is already ordered to show you the scarce ones first.

## When you are done

Zip this folder's `labels` directory, or just send back the two files inside
it, and they get merged in. Nothing is lost if you stop part-way - every
keystroke is written to disk straight away.
"""


def build(out: Path, cache_root: Path, labels_root: Path) -> Path:
    lectures = sorted(
        p for p in cache_root.iterdir()
        if p.is_dir() and (p / "board_route.json").exists()
    )
    if not lectures:
        raise SystemExit("no routed lectures to label; run --stages board_route")

    config = (ROOT / "config.yaml").read_text(encoding="utf-8")
    # Point the bundle at its own folders. PROJECT_ROOT is derived from where
    # the package sits, so a mirrored layout resolves without any edits.
    config = config.replace("cache: data/cache", "cache: cache")
    config = config.replace("labels: data/labels", "labels: labels")

    crops = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.md", READ_ME)
        archive.writestr("config.yaml", config)
        archive.write(ROOT / "app" / "labeling_app.py", "app/labeling_app.py")
        archive.writestr("lecturelens/__init__.py", PACKAGE_INIT)
        for name in MODULES:
            archive.write(ROOT / "lecturelens" / name, f"lecturelens/{name}")

        for lecture in lectures:
            video_id = lecture.name
            for name in NEEDED_JSON:
                source = lecture / f"{name}.json"
                if not source.exists():
                    continue
                payload = rewrite_paths(
                    json.loads(source.read_text(encoding="utf-8")),
                    video_id, to_relative=True,
                )
                # The bundle's cache lives at "cache/", not "data/cache/".
                archive.writestr(f"cache/{video_id}/{name}.json",
                                 json.dumps(payload, indent=2))
            for crop in sorted((lecture / "regions").glob("*.png")):
                archive.write(crop, f"cache/{video_id}/regions/{crop.name}")
                crops += 1

        # Labels so far, so nothing is relabelled and the ordering is honest.
        for name in ("board_regions_gold.json", "transcript_sentences.csv"):
            source = labels_root / name
            if source.exists():
                archive.write(source, f"labels/{name}")

    size = out.stat().st_size / 1e6
    print(f"{out}  ({size:.1f} MB, {crops} crops from {len(lectures)} lectures)")
    return out


def crop_key(path: str) -> tuple[str, str]:
    """(lecture, crop file) - the identity of a crop on any machine.

    The full path is not that identity. The bundle rewrites paths to be
    relative, so a teammate's labels come back saying
    `cache/<lecture>/regions/board_000_r00.png` while ours say
    `C:\\...\\data\\cache\\<lecture>\\regions\\board_000_r00.png`. Keying on
    the string made every returned label look new: the first real merge would
    have doubled the file with several hundred entries whose paths resolve
    nowhere.

    The bare file name is not the identity either - `board_000_r00.png` exists
    in every lecture - so the lecture has to be part of the key.
    """
    parts = Path(str(path).replace(chr(92), "/")).parts
    if len(parts) >= 3 and parts[-2] == "regions":
        return parts[-3], parts[-1]
    return "?", parts[-1] if parts else str(path)


def merge(incoming: Path, labels_root: Path) -> None:
    """Fold a teammate's labels into ours.

    Theirs wins on a crop both of us labelled, because the usual reason to run
    this is that they did work we do not have. Every disagreement is printed:
    two people reading the same crop differently is worth seeing, since it is
    the honest measure of how clear the label definitions are - the first real
    use of this found 50% disagreement and a kappa of 0.39, which said more
    about the label definitions than about either labeller.

    Our own path is kept for a crop we both labelled, so the file stays usable
    on this machine whoever's label wins.
    """
    if incoming.is_dir():
        files = {p.name: p.read_bytes() for p in incoming.iterdir()}
    else:
        with zipfile.ZipFile(incoming) as archive:
            files = {Path(n).name: archive.read(n)
                     for n in archive.namelist() if not n.endswith("/")}

    # ---- regions
    name = "board_regions_gold.json"
    if name in files:
        target = labels_root / name
        ours = (json.loads(target.read_text(encoding="utf-8"))
                if target.exists() else {"labels": []})
        theirs = json.loads(files[name].decode("utf-8"))
        by_crop = {crop_key(e["path"]): e for e in ours["labels"]}

        added = changed = 0
        for entry in theirs["labels"]:
            key = crop_key(entry["path"])
            existing = by_crop.get(key)
            if existing is None:
                added += 1
                by_crop[key] = entry
                continue
            if existing["label"] == entry["label"]:
                continue
            print(f"  disagreement on {key[0]}/{key[1]}: "
                  f"ours={existing['label']} theirs={entry['label']} "
                  f"(taking theirs)")
            changed += 1
            # Their label, our path: the entry has to stay openable here.
            by_crop[key] = {**existing, "label": entry["label"]}

        if target.exists():
            shutil.copy2(target, target.with_suffix(".json.before_merge"))
        merged = {"labels": sorted(by_crop.values(),
                                   key=lambda e: (e.get("video_id", ""),
                                                  e.get("board", 0),
                                                  e.get("order", 0)))}
        target.write_text(json.dumps(merged, indent=2, ensure_ascii=False),
                          encoding="utf-8")
        print(f"  regions: {added} new, {changed} changed, "
              f"{len(merged['labels'])} total")

    # ---- sentences
    name = "transcript_sentences.csv"
    if name in files:
        import csv
        import io

        target = labels_root / name
        ours: dict[tuple[str, int], dict] = {}
        if target.exists():
            with target.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    ours[(row["video_id"], int(row["index"]))] = row

        added = changed = 0
        for row in csv.DictReader(io.StringIO(files[name].decode("utf-8"))):
            if not row.get("label"):
                continue
            key = (row["video_id"], int(row["index"]))
            existing = ours.get(key)
            if existing is None:
                added += 1
            elif existing["label"] != row["label"]:
                print(f"  disagreement on {key}: ours={existing['label']} "
                      f"theirs={row['label']} (taking theirs)")
                changed += 1
            else:
                continue
            ours[key] = row

        if target.exists():
            shutil.copy2(target, target.with_suffix(".csv.before_merge"))
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["video_id", "index", "label", "text"])
            writer.writeheader()
            for key in sorted(ours):
                row = ours[key]
                writer.writerow({k: row.get(k, "") for k in
                                 ("video_id", "index", "label", "text")})
        print(f"  sentences: {added} new, {changed} changed, "
              f"{len(ours)} total")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None)
    parser.add_argument("--merge", default=None, metavar="ZIP_OR_DIR",
                        help="fold a teammate's returned labels back in")
    args = parser.parse_args(argv)

    from lecturelens.config import load_config

    config = load_config()
    cache_root = config.resolve_path("paths.cache")
    labels_root = config.resolve_path("paths.labels")

    if args.merge:
        merge(Path(args.merge), labels_root)
        return 0

    out = Path(args.out) if args.out else ROOT / "labeling_bundle.zip"
    build(out, cache_root, labels_root)
    print("\nSend this zip. They unzip it, run `pip install streamlit pyyaml`\n"
          "once, then `streamlit run app/labeling_app.py`.\n"
          "When they send the labels back:\n"
          "  python scripts/make_labeling_bundle.py --merge <their zip>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
