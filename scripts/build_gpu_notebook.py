"""Generate notebooks/board_reading_gpu.ipynb.

The notebook is generated rather than hand-edited because a .ipynb is JSON
with embedded source and output, which is painful to review in a diff and easy
to commit with stale cell output in it. Editing this file and re-running keeps
the notebook reproducible and the diffs readable.

    python scripts/build_gpu_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "notebooks" / "board_reading_gpu.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip().splitlines(keepends=True)}


CELLS = [
    md("""
# Reading a lecture's board on a GPU

Some board reading is impractical on a laptop CPU. On the handwriting lecture
`fSBg_3qTmwI`, pix2tex took roughly **ten minutes per region**, and that lecture
has 32 equation regions — about five hours. On a T4 the same work is seconds per
region.

This notebook runs only the stages that need the GPU: `ocr`, `ocr_correct`,
`align`, `fuse`. Everything before them — keyframe extraction, board
preprocessing, routing — already ran locally, so **the video is not uploaded**;
only the processed board crops are, about 37 MB.

**Before you start:** Runtime → Change runtime type → **T4 GPU**.

Then, on your machine:

```
python scripts/make_gpu_bundle.py --id fSBg_3qTmwI
```

and upload the zip it writes when the upload cell asks for it.
"""),
    md("## 1. Confirm there is actually a GPU\n\n"
       "Worth checking rather than assuming: Colab will happily give you a CPU "
       "runtime, and the whole point of coming here is the GPU. If this says "
       "`cuda available: False`, fix the runtime type before going on — "
       "otherwise this notebook is slower than your laptop."),
    code("""
!nvidia-smi || echo "no GPU - change the runtime type"
"""),
    md("## 2. Install the dependencies\n\n"
       "Only what the board stages need. This takes a few minutes and prints a "
       "lot; the last line is what matters."),
    code("""
%pip install -q "pix2tex==0.1.4" "paddleocr>=3.0" paddlepaddle-gpu \\
    "transformers>=4.44" rapidfuzz keybert sentence-transformers \\
    "opencv-python-headless" scikit-image pyyaml python-dotenv 2>&1 | tail -3
print("installed")
"""),
    md("## 3. Upload the bundle\n\n"
       "The zip from `scripts/make_gpu_bundle.py`. It carries the `lecturelens` "
       "package, `config.yaml`, and the lecture's cached board crops — so the "
       "code that runs here is the same code as at home, not a copy that has "
       "drifted from it."),
    code("""
import zipfile, pathlib, os

from google.colab import files

uploaded = files.upload()
name = next(iter(uploaded))
work = pathlib.Path("/content/work")
work.mkdir(exist_ok=True)
with zipfile.ZipFile(name) as archive:
    archive.extractall(work)

os.chdir(work)
video_id = next(p.name for p in (work / "cache").iterdir() if p.is_dir())
print("lecture:", video_id)
print("boards:", len(list((work / "cache" / video_id / "boards").glob("*"))))
print("regions:", len(list((work / "cache" / video_id / "regions").glob("*"))))
"""),
    md("## 4. Run the board stages\n\n"
       "`device='cuda'` is the only difference from a local run. The stages "
       "cache to disk exactly as they do at home, so if the Colab session dies "
       "part-way you can re-upload and the finished stages are skipped rather "
       "than redone.\n\n"
       "Expect the first call to download the TrOCR and pix2tex weights."),
    code("""
import logging, sys, time

sys.path.insert(0, "/content/work")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    datefmt="%H:%M:%S", force=True)

from lecturelens import pipeline
from lecturelens.cache import Cache
from lecturelens.config import load_config

config = load_config("/content/work/config.yaml")
cache = Cache(root="/content/work/cache", video_id=video_id, enabled=True)
ctx = pipeline.PipelineContext(
    source=f"local:{video_id}", config=config, cache=cache,
    device="cuda", results={}, output_dir=None,
)

for name in ("ocr", "ocr_correct", "align", "fuse"):
    stage = pipeline.STAGES_BY_NAME[name]
    started = time.time()
    ctx.results[name] = stage.run(ctx)
    print(f"{name}: {time.time() - started:.0f}s")
"""),
    md("## 5. Look at what it read\n\n"
       "Before downloading anything, read some of it. Phase 3 found that board "
       "output can be confidently wrong — rotated boxes, lines in the wrong "
       "order, equations recognised as garbage — and a CER computed later will "
       "not tell you *why*. Reading twenty regions takes a minute and tells you "
       "whether this run is worth keeping at all."),
    code("""
readings = ctx.results["ocr_correct"]["readings"]
stats = ctx.results["ocr_correct"]["stats"]
print(stats, "\\n")

shown = 0
for reading in readings:
    for region in reading.get("regions", []):
        content = str(region.get("content") or "").strip()
        if not content:
            continue
        print(f"[{reading['timestamp']:7.1f}s {region['used_label']:>11}] "
              f"{content[:110]}")
        shown += 1
        if shown >= 25:
            break
    if shown >= 25:
        break
"""),
    md("## 6. Send the results back\n\n"
       "Only the four JSON files. The board images came from your machine and "
       "do not need a return trip.\n\n"
       "Then, at home:\n\n"
       "```\npython scripts/make_gpu_bundle.py --id <id> --unpack "
       "<id>_gpu_results.zip\n```\n\n"
       "which keeps whatever was there as `*.before_gpu.json`, so a GPU run "
       "that turns out worse than the local one can be undone."),
    code("""
import zipfile

out = f"/content/{video_id}_gpu_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
    for name in ("ocr", "ocr_correct", "align", "fuse"):
        path = f"/content/work/cache/{video_id}/{name}.json"
        archive.write(path, f"{name}.json")

print(out)
files.download(out)
"""),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}


def main() -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(NOTEBOOK, indent=1) + "\n", encoding="utf-8")
    print(f"{TARGET}  ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
