"""Drive the Streamlit app in a real browser and report what rendered.

A Streamlit page renders client-side, so an HTTP 200 proves only that the
shell was served: a Python exception in the script still returns 200 and an
empty page. This loads the app the way a person would, opens a processed
lecture, visits every tab, and fails loudly if any of them show a traceback.

    python scripts/smoke_app.py --url http://localhost:8502
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TABS = ("Notes", "Board", "Quiz", "Concept map", "Chapters")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8502")
    parser.add_argument("--lecture", default="Ray Optics",
                        help="substring of the processed lecture to open")
    parser.add_argument("--shots", default=None, help="directory for screenshots")
    args = parser.parse_args(argv)

    from playwright.sync_api import sync_playwright

    shots = Path(args.shots) if args.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    problems: list[str] = []
    js_errors: list[str] = []

    with sync_playwright() as play:
        browser = play.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 1100})
        page.on("pageerror", lambda e: js_errors.append(str(e)))
        page.goto(args.url, wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(5000)

        if "LectureLens" not in page.inner_text("body"):
            problems.append("the app title never rendered")

        # Open the processed lecture through the sidebar selectbox.
        try:
            page.get_by_role("combobox").first.click()
            page.wait_for_timeout(1200)
            page.get_by_text(args.lecture, exact=False).first.click()
            page.wait_for_timeout(9000)
        except Exception as exc:                       # noqa: BLE001
            problems.append(f"could not open a lecture: {exc}")

        body = page.inner_text("body")
        missing = [tab for tab in TABS if tab not in body]
        if missing:
            problems.append(f"tabs missing: {missing}")
        if shots:
            page.screenshot(path=str(shots / "app_notes.png"))

        for tab in TABS:
            try:
                page.get_by_role("tab", name=tab).click()
                page.wait_for_timeout(5000)
                text = page.inner_text("body")
                if "Traceback" in text:
                    problems.append(f"{tab}: traceback on the page")
                if len(text) < 300:
                    problems.append(f"{tab}: rendered almost nothing")
                print(f"  {tab:<13} ok ({len(text)} chars)")
                if shots:
                    page.screenshot(
                        path=str(shots / f"app_{tab.lower().replace(' ', '_')}.png")
                    )
            except Exception as exc:                   # noqa: BLE001
                problems.append(f"{tab}: {exc}")

        browser.close()

    if js_errors:
        problems.append(f"javascript errors: {js_errors[:3]}")

    print()
    if problems:
        print("FAILED")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("All tabs rendered with no errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
