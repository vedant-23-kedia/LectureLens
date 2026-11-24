"""PDF export via headless Chromium.

WeasyPrint is the obvious choice and is the wrong one here, for two reasons
recorded in the README: it needs the GTK runtime, which is an admin installer
and the most common cause of install failure on Windows, and it cannot typeset
LaTeX. Those equations are the whole reason the equation expert exists, so a
PDF that renders them as raw `\\frac{1}{f}` would throw away Phase 3's work at
the last step.

Chromium arrives through `playwright install chromium` with no system
libraries, and renders MathJax. So the pipeline is Markdown -> HTML -> MathJax
-> print to PDF, and the equations come out as equations.

Images are referenced as absolute `file://` URLs because the page is rendered
from a temporary file whose directory is not the cache; relative paths would
silently produce a PDF of broken-image icons.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

#: The SVG build, not the CHTML one, and this is the whole reason the
#: equations were invisible in the exported PDFs.
#:
#: CHTML sets each glyph in a MathJax web font and draws a fraction's bar as
#: a CSS border. On screen that is fine. Printing it through Chromium, the
#: border is painted and the web font is not embedded, so every formula came
#: out as its fraction bars hanging in white space - the "where are the
#: formulas" fault, which looked like missing content and was missing fonts.
#: It was missed at first by screenshotting the HTML, where it renders
#: perfectly, instead of rasterising the PDF.
#:
#: The SVG build emits glyphs as vector paths. There is no font to embed, no
#: border to lose, and the output is identical on any machine opening the
#: file.
_MATHJAX = (
    "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-svg.js"
)

_CSS = """
:root { color-scheme: light; }
body {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55; max-width: 46em; margin: 2.2em auto; padding: 0 1.2em;
  color: #1a1a1a;
}
h1 { font-size: 1.9em; border-bottom: 3px solid #2d6cdf; padding-bottom: .3em; }
h2 { font-size: 1.35em; margin-top: 1.8em; color: #14346e;
     border-bottom: 1px solid #dde3ec; padding-bottom: .2em; }
h3 { font-size: 1.05em; margin-top: 1.2em; color: #33415c;
     text-transform: uppercase; letter-spacing: .04em; }
blockquote {
  margin: .8em 0; padding: .6em 1em; background: #f4f7fb;
  border-left: 4px solid #2d6cdf; white-space: pre-wrap;
}
code { background: #eef2f8; padding: .1em .35em; border-radius: 3px;
       font-size: .92em; }
img { max-width: 100%; border: 1px solid #d7dde8; border-radius: 4px;
      margin: .6em 0; }
em { color: #555; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 2em 0; }
a { color: #2d6cdf; text-decoration: none; }
/* A section should not be split across a page break mid-thought. */
h2 { break-after: avoid-page; }
blockquote, img { break-inside: avoid-page; }
/* Nor should a formula. One straddled a page boundary and was printed
   over the figure above it, clipped halfway down. */
mjx-container { break-inside: avoid-page; }
mjx-container[display="true"] { margin: .9em 0; }
/* A wide formula overflows the text column rather than being cut off at
   the page edge, which is how the lens-maker equation lost its right-hand
   side. */
mjx-container[display="true"] svg { max-width: 100%; height: auto; }
@page { margin: 16mm 14mm; }
"""


def _absolute_images(markdown: str, base: Path) -> str:
    """Rewrite image paths to file:// URLs so Chromium can actually load them."""
    def fix(match: re.Match) -> str:
        alt, target = match.group(1), match.group(2).strip()
        if target.startswith(("http://", "https://", "file://", "data:")):
            return match.group(0)
        path = Path(target)
        if not path.is_absolute():
            path = (base / path).resolve()
        return f"![{alt}]({path.as_uri()})" if path.exists() else match.group(0)

    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", fix, markdown)


def markdown_to_html(markdown_text: str, title: str, base: Path | None = None) -> str:
    """Markdown -> a standalone HTML page with MathJax wired up."""
    import markdown as md

    from lecturelens.mathtext import protect_math, restore_math, tidy_math

    if base is not None:
        markdown_text = _absolute_images(markdown_text, base)

    # Order matters. Tidy first, so `$50$` becomes the word 50 and is never
    # protected as mathematics; then lift what remains out of the converter's
    # reach. Letting python-markdown see TeX is what put `<br />` inside the
    # `$$` blocks and left equations as source on the page.
    markdown_text, counts = tidy_math(markdown_text)
    if any(counts.values()):
        log.info("maths: %d span(s) unwrapped as text, %d tidied, %d display",
                 counts["unwrapped"], counts["tidied"], counts["display"])
    markdown_text, spans = protect_math(markdown_text)

    body = md.markdown(
        markdown_text,
        extensions=["extra", "sane_lists", "toc", "nl2br"],
    )
    body = restore_math(body, spans)
    # Moving a display equation onto its own block can leave the paragraph it
    # was lifted out of with nothing in it, which prints as a blank line.
    body = re.sub(r"<p>\s*</p>\s*", "", body)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<script>
window.__mathjaxDone = false;
window.MathJax = {{
  tex: {{
    // `$...$` is listed because it is what the summariser actually writes.
    // Without it, every inline formula in the prose printed as raw TeX - the
    // single largest source of "broken math" in the reviewed PDFs.
    inlineMath: [['\\\\(', '\\\\)'], ['$', '$']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true,
    processEnvironments: true
  }},
  // Glyphs as vector paths. `fontCache: 'none'` rather than the default
  // 'local': 'local' emits each glyph once into a shared <defs> and
  // references it with <use>, which is smaller and which Chromium's print
  // path does not always resolve - the same class of fault as the missing
  // web font. Repeating the paths costs a little size and always prints.
  svg: {{ fontCache: 'none', scale: 1.0 }},
  options: {{
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
    ignoreHtmlClass: 'no-math'
  }},
  startup: {{
    pageReady: () => MathJax.startup.defaultPageReady()
      .then(() => {{ window.__mathjaxDone = true; }})
      .catch(() => {{ window.__mathjaxDone = true; }})
  }}
}};
</script>
<script id="MathJax-script" async src="{_MATHJAX}"></script>
<style>{_CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""


def write_pdf(
    markdown_text: str,
    path: str | Path,
    title: str = "Lecture notes",
    base: Path | None = None,
    timeout_ms: int = 60000,
    math_timeout_ms: int = 20000,
) -> Path | None:
    """Render to PDF. Returns None if Chromium is not installed.

    A missing browser is a setup step the user has not run yet, not a bug, so
    it is reported with the command to fix it and the Markdown still stands.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    html = markdown_to_html(markdown_text, title, base=base)

    html_path = path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        log.warning("playwright not installed; wrote %s but no PDF", html_path)
        return None

    try:
        with sync_playwright() as play:
            browser = play.chromium.launch()
            page = browser.new_page()
            page.goto(html_path.as_uri(), wait_until="load", timeout=timeout_ms)
            # MathJax typesets after load, so printing immediately can capture
            # raw TeX. Wait for its own pageReady hook to signal - but never
            # fail the PDF over it: if the CDN is unreachable the equations
            # stay as TeX, which is worse than typeset and far better than no
            # document at all.
            try:
                page.wait_for_function(
                    "() => window.__mathjaxDone === true", timeout=math_timeout_ms
                )
            except Exception:
                log.warning(
                    "MathJax did not finish within %.0fs (offline?); printing "
                    "anyway, equations may appear as raw TeX",
                    math_timeout_ms / 1000,
                )
            page.pdf(path=str(path), format="A4", print_background=True,
                     margin={"top": "16mm", "bottom": "16mm",
                             "left": "14mm", "right": "14mm"})
            browser.close()
    except Exception as exc:
        log.warning(
            "PDF rendering failed (%s). The HTML is at %s. If Chromium is "
            "missing, run:  python -m playwright install chromium",
            exc, html_path,
        )
        return None

    # The HTML was only a staging post for Chromium; leaving it beside the
    # PDF invites the question of which one is the deliverable.
    try:
        html_path.unlink()
    except OSError:
        pass

    log.info("wrote %s", path)
    return path
