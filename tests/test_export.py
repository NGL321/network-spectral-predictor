"""The HTML export swaps nbconvert's font-dependent MathJax 2 for MathJax 3 SVG, and fails loudly if it cannot."""

import pytest

from nsp import export


def test_export_swaps_mathjax_for_svg_output():
    nbformat = pytest.importorskip("nbformat")
    nbconvert = pytest.importorskip("nbconvert")
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(r"An underbrace: $\underbrace{x_v}_{\text{state}}$ and $$A \otimes B$$")]
    html, _ = nbconvert.HTMLExporter().from_notebook_node(nb)
    assert "mathjax/2.7.7" in html  # the installed template still has the block we replace
    out = export.mathjax_svg(html)
    assert export.MATHJAX in out and "mathjax/2.7.7" not in out and "x-mathjax-config" not in out
    assert r"$\underbrace{x_v}_{\text{state}}$" in out  # the TeX itself is untouched


def test_export_html_writes_a_font_free_page(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbconvert")
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(r"$$\begin{bmatrix} 0 & 1 \\ -\omega_0^2 & 0 \end{bmatrix}$$"),
                nbformat.v4.new_code_cell("input_marker = 1")]
    path = tmp_path / "tiny.ipynb"
    nbformat.write(nb, path)
    for no_input in (False, True):
        page = export.export_html(path, tmp_path / "html", no_input=no_input)
        html = page.read_text(encoding="utf-8")
        assert export.MATHJAX in html and "mathjax/2.7.7" not in html
        assert r"\\ -\omega_0^2" in html  # the row break survives the Markdown conversion
        assert ("input_marker" in html) != no_input


def test_export_refuses_a_page_without_the_block():
    with pytest.raises(RuntimeError):
        export.mathjax_svg("<html><body>$x$</body></html>")
