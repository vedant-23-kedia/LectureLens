"""Drive the labelling tool in a real browser and check one-key labelling works.

The keyboard layer is the one part of this tool that depends on how Streamlit
happens to render: it listens in a component iframe and clicks a button in the
parent page. That can break silently on a Streamlit upgrade, and the failure
looks like "my keypresses do nothing" in the middle of a labelling session.

So this presses an actual key in an actual browser and checks that a label was
written to disk. It labels a crop and then undoes it, so running the check does
not leave a label nobody chose sitting in the gold set.

    python scripts/smoke_labeling.py --url http://localhost:8503
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8503")
    parser.add_argument("--shots", default=None)
    args = parser.parse_args(argv)

    from lecturelens.config import load_config

    gold = load_config().resolve_path("paths.labels") / "board_regions_gold.json"
    backup = gold.with_suffix(".json.smokebackup")
    if gold.exists():
        shutil.copy2(gold, backup)

    def count() -> int:
        if not gold.exists():
            return 0
        return len(json.loads(gold.read_text(encoding="utf-8"))["labels"])

    before = count()
    problems: list[str] = []
    shots = Path(args.shots) if args.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as play:
            browser = play.chromium.launch()
            page = browser.new_page(viewport={"width": 1500, "height": 1000})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            # Not "networkidle": the keyboard component keeps a connection
            # open, so the network never goes idle and the wait times out even
            # though the page rendered perfectly.
            page.goto(args.url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_selector("button", timeout=60000)
            page.wait_for_timeout(6000)

            body = page.inner_text("body")
            if "LectureLens labelling" not in body:
                problems.append("the page never rendered")
            for expected in ("Board regions", "Transcript sentences"):
                if expected not in body:
                    problems.append(f"missing tab: {expected}")

            # The region tab is first and already open.
            if "Model suggests" not in body:
                problems.append("no crop was offered to label")
            if shots:
                page.screenshot(path=str(shots / "label_regions.png"))

            # The real test: press "1" and see whether a label lands on disk.
            page.keyboard.press("1")
            page.wait_for_timeout(6000)
            after_key = count()
            if after_key == before + 1:
                print(f"  keyboard   ok   pressing 1 wrote a label "
                      f"({before} -> {after_key})")
            else:
                problems.append(
                    f"pressing 1 did not write a label ({before} -> {after_key}); "
                    "the buttons still work with the mouse"
                )

            # Undo, so the check leaves nothing behind.
            if after_key > before:
                try:
                    # Matched by its leading "u", which the keyboard handler
                    # also keys on, so the two cannot drift apart over a
                    # wording change the way an exact string would.
                    import re as _re

                    page.get_by_role(
                        "button", name=_re.compile(r"^u\s", _re.I)
                    ).first.click()
                    page.wait_for_timeout(5000)
                    if count() == before:
                        print("  undo       ok   the label was removed again")
                    else:
                        problems.append(f"undo left {count()} labels, expected {before}")
                except Exception as exc:              # noqa: BLE001
                    problems.append(f"undo button: {exc}")

            # The sentence tab.
            page.get_by_role("tab", name="Transcript sentences").click()
            page.wait_for_timeout(7000)
            text = page.inner_text("body")
            if "Traceback" in text:
                problems.append("sentences tab: traceback on the page")
            elif "labelled here" not in text and "Every sentence" not in text:
                problems.append("sentences tab rendered nothing useful")
            else:
                print("  sentences  ok   the tab rendered")
            if shots:
                page.screenshot(path=str(shots / "label_sentences.png"))

            if errors:
                problems.append(f"javascript errors: {errors[:2]}")
            browser.close()
    finally:
        # Always put the gold file back exactly as it was.
        if backup.exists():
            shutil.copy2(backup, gold)
            backup.unlink()
        elif gold.exists() and before == 0:
            gold.unlink()

    print()
    if problems:
        print("FAILED")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("One-key labelling works, and the gold file was restored.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
