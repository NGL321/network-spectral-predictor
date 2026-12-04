"""Export a notebook to a standalone HTML page whose math renders without web fonts.

nbconvert's HTML template loads MathJax 2 with CommonHTML output, which draws math with MathJax's own web fonts,
fetched from the CDN at view time. Where a page is served under a strict font policy (a published claude.ai artifact
accepts fonts only from Google Fonts), those fonts are blocked and MathJax falls back to system fonts: braces turn
into rows of boxes, bracketed matrices come apart, and variables lose their italics. The TeX is fine; the glyphs are
missing.

`export_html` therefore swaps that block for MathJax 3 with SVG output, which draws every glyph as an SVG path from
data inside the script itself, so it needs no font at all. Same delimiters and options as nbconvert's configuration
(`$...$`, `$$...$$`, `\\(...\\)`, `\\[...\\]`, escapes, AMS numbering). One difference: MathJax 3 has no automatic
line breaking, so a display equation wider than the page (on a phone) scrolls sideways instead. (A brace label made
zero-width with \\mathclap would be clipped by that scroll box where it sticks out past its formula; the notebooks
use two-line \\substack labels instead, which every renderer supports.)
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg-full.js"

MATHJAX_BLOCK = f"""<!-- MathJax 3, SVG output: every glyph is drawn as a path, so no web fonts are needed (nsp.export) -->
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true,
    processEnvironments: true,
    tags: 'ams'
  }},
  svg: {{ fontCache: 'global' }}
}};
</script>
<script defer src="{MATHJAX}"></script>
<style>
/* a display wider than the page scrolls sideways; JupyterLab's `svg {{ max-width: 100% }}` would shrink it instead */
mjx-container[jax="SVG"][display="true"] {{ overflow-x: auto; overflow-y: hidden; max-width: 100%; }}
mjx-container[jax="SVG"] > svg {{ max-width: none; }}
</style>
<!-- End of MathJax 3 -->"""

# nbconvert's own markers around its MathJax 2 block (templates/base/mathjax.html.j2)
_NBCONVERT_BLOCK = re.compile(r"<!-- Load mathjax -->.*?<!-- End of mathjax configuration -->", re.DOTALL)


def mathjax_svg(html: str) -> str:
    """Replace nbconvert's MathJax 2 block with the MathJax 3 SVG block. Fails loudly if the block is not found
    exactly once (a changed nbconvert template must not silently ship pages with the font-dependent renderer)."""
    out, k = _NBCONVERT_BLOCK.subn(lambda _: MATHJAX_BLOCK, html)
    if k != 1:
        raise RuntimeError(f"expected one nbconvert MathJax block, found {k}: has nbconvert's template changed?")
    return out


def export_html(path, out_dir, no_input: bool = False, cwd=None) -> Path:
    """nbconvert `path` to `out_dir/<stem>.html` (code cells hidden if no_input), then make its math font-free."""
    path, out_dir = Path(path).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = ["--no-input"] if no_input else []
    cmd = [sys.executable, "-m", "nbconvert", "--to", "html", *flags, "--output-dir", str(out_dir), str(path)]
    subprocess.run(cmd, check=True, cwd=cwd)
    page = out_dir / f"{path.stem}.html"
    page.write_text(mathjax_svg(page.read_text(encoding="utf-8")), encoding="utf-8")
    return page
