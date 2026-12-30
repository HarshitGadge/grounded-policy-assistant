"""Runs IBM's Granite Docling V2 on a page. Run with `pytest -m live`.

It needs the docling extra (transformers and torch) and downloads the model from
Hugging Face on first use, so it is skipped where they are not installed. The Docling
workflow runs it on a CPU runner. $GPA_DOCLING_MODEL picks another model.
"""

import os
import time

import pytest

from policy_assistant.pdf import DEFAULT_DOCLING_MODEL, PdfSource, build_pdf_corpus, make_converter

from ..pdf_fixture import write_pdf

pytestmark = pytest.mark.live

pytest.importorskip("pypdfium2")
pytest.importorskip("docling_core")
pytest.importorskip("transformers")
pytest.importorskip("torch")

PAGE = [
    "Electronic Fund Transfers",
    "",
    "Error resolution",
    "",
    "A financial institution shall investigate an alleged error within ten business days",
    "of receiving a notice of error from the consumer.",
]


def test_granite_docling_reads_a_page(tmp_path):
    model = os.environ.get("GPA_DOCLING_MODEL", DEFAULT_DOCLING_MODEL)
    pdf = write_pdf(tmp_path / "guide.pdf", [PAGE], title="Test guide")
    converter = make_converter(f"docling:{model}")
    start = time.perf_counter()
    manifest = build_pdf_corpus(tmp_path / "out", [PdfSource(pdf)], converter)
    seconds = time.perf_counter() - start
    markdown = (next((tmp_path / "out" / "pages").rglob("page-0001.md"))).read_text()
    print(f"\n{model}: one page in {seconds:.1f} s (including loading the model)\n{markdown}")
    assert manifest["chunks"] >= 1
    text = " ".join(markdown.split()).lower()
    assert "ten business days" in text
    assert "error resolution" in text
