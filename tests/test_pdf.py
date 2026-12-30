import json

import pytest

from policy_assistant import cli
from policy_assistant.pdf import (
    Block,
    DoclingConverter,
    PdfSource,
    TextLayerConverter,
    build_pdf_corpus,
    citation,
    make_converter,
    markdown_blocks,
    page_groups,
    parse_pages,
)

from .pdf_fixture import GUIDE_PAGES, write_pdf

pytest.importorskip("pypdfium2")

# DocLang as Granite Docling writes it (docling-core's own serializer wrote these).
PAGE_1_DOCLANG = """<doclang version="0.11">
  <heading>Prepaid Accounts Compliance Guide</heading>
  <heading level="2">1. Disclosures</heading>
  <text>A financial institution must give a short form disclosure before a consumer acquires a prepaid account.</text>
  <heading level="2">2. Fees</heading>
  <table>
    <ched/>
    Fee
    <ched/>
    Amount
    <nl/>
    <fcel/>
    Monthly
    <fcel/>
    $5
    <nl/>
  </table>
</doclang>"""
PAGE_2_DOCLANG = """<doclang version="0.11">
  <text>A fee schedule must also be posted on the institution's website.</text>
  <heading level="2">3. Error resolution</heading>
  <text>An institution has ten business days to investigate an error notice.</text>
</doclang>"""


@pytest.fixture
def guide(tmp_path):
    return write_pdf(tmp_path / "prepaid-guide.pdf", GUIDE_PAGES, title="Prepaid Guide")


class FakeDocling:
    """Stands in for the model: returns DocLang for each page image it is shown."""

    def __init__(self, pages):
        self.pages = list(pages)
        self.images = []

    def __call__(self, image):
        self.images.append(image)
        return self.pages[len(self.images) - 1]


# ------------------------------------------------------------------ converters


def test_text_layer_reads_each_page(guide):
    import pypdfium2

    pdf = pypdfium2.PdfDocument(guide)
    try:
        first, second = (TextLayerConverter().convert(pdf[i]) for i in range(2))
    finally:
        pdf.close()
    assert "short form disclosure" in first
    assert "Prepaid Accounts Compliance Guide" in first
    assert "ten business days" in second
    assert "ten business days" not in first


def test_docling_renders_the_page_and_returns_markdown(guide):
    pytest.importorskip("docling_core")
    import pypdfium2

    fake = FakeDocling([PAGE_1_DOCLANG])
    converter = DoclingConverter(dpi=144, generate=fake)
    pdf = pypdfium2.PdfDocument(guide)
    try:
        markdown = converter.convert(pdf[0])
    finally:
        pdf.close()
    # A letter page (612 x 792 points) at 144 DPI is 1224 x 1584 pixels.
    assert fake.images[0].size == (1224, 1584)
    assert fake.images[0].mode == "RGB"
    assert "## 1. Disclosures" in markdown
    assert "| Monthly | $5" in markdown


def test_make_converter():
    assert make_converter("text").name == "text"
    docling = make_converter("docling", generate=lambda image: "")
    assert docling.name == "docling:ibm-granite/granite-docling-v2-500m"
    other = make_converter("docling:ibm-granite/granite-docling-v2-2b", generate=lambda i: "")
    assert other.name == "docling:ibm-granite/granite-docling-v2-2b"
    for bad in ("pdfminer", "text:x", ""):
        with pytest.raises(ValueError, match="unknown PDF parser"):
            make_converter(bad)
    with pytest.raises(ValueError, match="dpi"):
        make_converter("docling", dpi=10, generate=lambda i: "")


# ------------------------------------------------------------------ chunking


def test_markdown_blocks_follow_headings_and_keep_tables_whole():
    markdown = (
        "# Guide\n\n## Fees\n\nIntro line one\nline two\n\n"
        "| Fee | Amount |\n|---|---|\n| Monthly | $5 |\n\n<!-- image -->\n\n## Errors\n\nTen days."
    )
    blocks, last = markdown_blocks(markdown, heading="Earlier")
    assert [(b.heading, b.text.splitlines()[0]) for b in blocks] == [
        ("Fees", "Intro line one"),
        ("Fees", "| Fee | Amount |"),
        ("Errors", "Ten days."),
    ]
    assert blocks[1].text.count("\n") == 2  # the whole table
    assert last == "Errors"


def test_text_before_the_first_heading_keeps_the_heading_from_the_page_before():
    blocks, last = markdown_blocks("continued text\n\n## Next\n\nmore", heading="Fees")
    assert [(b.heading, b.text) for b in blocks] == [("Fees", "continued text"), ("Next", "more")]
    assert last == "Next"


def test_page_groups_never_mix_headings_and_respect_max_chars():
    blocks = [
        Block("A", "one. " * 10),
        Block("A", "two. " * 10),
        Block("B", "three."),
        Block("B", "Long sentence here. " * 20),
    ]
    groups = page_groups(blocks, max_chars=120)
    assert all(len(text) <= 120 for _, text in groups)
    headings = [h for h, _ in groups]
    assert headings == sorted(headings)  # all of A, then all of B
    assert {h for h, _ in groups} == {"A", "B"}
    for heading, text in groups:
        assert heading == ("A" if "one." in text or "two." in text else "B")
    # Everything is still there.
    joined = " ".join(text for _, text in groups)
    assert joined.count("Long sentence here.") == 20


def test_a_word_longer_than_max_chars_is_cut():
    groups = page_groups([Block("", "x" * 250)], max_chars=100)
    assert [len(t) for _, t in groups] == [100, 100, 50]


def test_citation():
    assert citation("Prepaid Guide", 3, "2. Fees") == "Prepaid Guide, p. 3, 2. Fees"
    assert citation("Prepaid Guide", 3, "") == "Prepaid Guide, p. 3"


@pytest.mark.parametrize(
    "spec, count, expected",
    [(None, 3, [1, 2, 3]), ("2", 3, [2]), ("1-2,3", 5, [1, 2, 3]), ("2-9", 3, [2, 3])],
)
def test_parse_pages(spec, count, expected):
    assert parse_pages(spec, count) == expected


@pytest.mark.parametrize("spec", ["0", "3-1", "a-b", "9"])
def test_parse_pages_rejects(spec):
    with pytest.raises(ValueError):
        parse_pages(spec, 3)


# ------------------------------------------------------------------ corpus


def test_build_with_docling_cites_page_and_heading(tmp_path, guide):
    pytest.importorskip("docling_core")
    fake = FakeDocling([PAGE_1_DOCLANG, PAGE_2_DOCLANG])
    converter = DoclingConverter(generate=fake)
    out = tmp_path / "corpus"
    manifest = build_pdf_corpus(out, [PdfSource(guide)], converter)
    records = [json.loads(line) for line in (out / "corpus.jsonl").open()]
    citations = [r["citation"] for r in records]
    assert citations == [
        "Prepaid Guide, p. 1, 1. Disclosures",
        "Prepaid Guide, p. 1, 2. Fees",
        # Page 2 starts under the heading page 1 ended with.
        "Prepaid Guide, p. 2, 2. Fees",
        "Prepaid Guide, p. 2, 3. Error resolution",
    ]
    assert "| Monthly | $5" in records[1]["text"]
    assert all(r["part"] == "prepaid-guide" and r["source"] == "pdf" for r in records)
    assert [r["page"] for r in records] == [1, 1, 2, 2]
    assert all(r["title"] == r["citation"] for r in records)
    assert len({r["_id"] for r in records}) == len(records)
    doc = manifest["documents"][0]
    assert manifest["parser"] == "docling:ibm-granite/granite-docling-v2-500m"
    assert (doc["pages"], doc["pages_converted"], doc["pages_cached"]) == (2, 2, 0)
    assert len(doc["sha256"]) == 64
    assert json.loads((out / "manifest.json").read_text()) == manifest


def test_rebuild_reads_the_saved_pages(tmp_path, guide):
    pytest.importorskip("docling_core")
    out = tmp_path / "corpus"
    first = build_pdf_corpus(
        out, [PdfSource(guide)], DoclingConverter(generate=FakeDocling([PAGE_1_DOCLANG] * 2))
    )

    def no_model(image):
        raise AssertionError("the cached pages should be used")

    second = build_pdf_corpus(out, [PdfSource(guide)], DoclingConverter(generate=no_model))
    assert second["documents"][0]["pages_cached"] == 2
    assert second["chunks"] == first["chunks"]
    # Another parser does not reuse the model's pages.
    text = build_pdf_corpus(out, [PdfSource(guide)], TextLayerConverter())
    assert text["documents"][0]["pages_converted"] == 2


def test_build_with_the_text_layer_and_a_page_range(tmp_path, guide):
    out = tmp_path / "corpus"
    manifest = build_pdf_corpus(
        out, [PdfSource(guide, title="CFPB guide", doc_id="cfpb")], TextLayerConverter(), pages="2"
    )
    records = [json.loads(line) for line in (out / "corpus.jsonl").open()]
    assert [r["citation"] for r in records] == ["CFPB guide, p. 2"]
    assert "ten business days" in records[0]["text"]
    assert records[0]["part"] == "cfpb"
    assert manifest["documents"][0]["pages_read"] == 1


def test_the_title_falls_back_to_the_file_name(tmp_path):
    path = write_pdf(tmp_path / "Bulletin 2026-01.pdf", [["Some text."]])
    build_pdf_corpus(tmp_path / "out", [PdfSource(path)], TextLayerConverter())
    record = json.loads((tmp_path / "out" / "corpus.jsonl").read_text().splitlines()[0])
    assert record["citation"] == "Bulletin 2026-01, p. 1"
    assert record["part"] == "bulletin-2026-01"


def test_a_pdf_with_no_text_is_an_error(tmp_path):
    path = write_pdf(tmp_path / "blank.pdf", [[]])
    with pytest.raises(ValueError, match="no text found"):
        build_pdf_corpus(tmp_path / "out", [PdfSource(path)], TextLayerConverter())


def test_two_pdfs_with_the_same_id_are_an_error(tmp_path, guide):
    with pytest.raises(ValueError, match="share a document id"):
        build_pdf_corpus(
            tmp_path / "out",
            [PdfSource(guide, doc_id="x"), PdfSource(guide, doc_id="x")],
            TextLayerConverter(),
        )


def test_ragbench_can_load_the_pdf_corpus(tmp_path, guide):
    ragbench = pytest.importorskip("ragbench")
    build_pdf_corpus(tmp_path, [PdfSource(guide)], TextLayerConverter())
    doc = json.loads((tmp_path / "corpus.jsonl").read_text().splitlines()[0])["_id"]
    (tmp_path / "queries.jsonl").write_text('{"_id": "q1", "text": "how long to investigate"}\n')
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels" / "test.tsv").write_text(f"query-id\tcorpus-id\tscore\nq1\t{doc}\t1\n")
    assert ragbench.load_beir(tmp_path).summary()["documents"] >= 1


# ------------------------------------------------------------------ command line


def test_cli_builds_a_pdf_corpus_and_indexes_it_with_the_regulations(
    tmp_path, guide, part_xml, monkeypatch, capsys
):
    from policy_assistant import corpus

    monkeypatch.setattr(corpus, "fetch_part", lambda t, p, d: part_xml)
    regs, pdfs = tmp_path / "regs", tmp_path / "pdfs"
    qdrant = str(tmp_path / "qdrant")
    cli.main(["corpus", "build", "--date", "2026-01-01", "--part", "99:9999", "--out", str(regs)])
    assert cli.main(["corpus", "pdf", str(guide), "--out", str(pdfs), "--doc-id", "guide"]) == 0
    printed = capsys.readouterr().out
    assert "prepaid-guide.pdf (guide): 2 of 2 pages, 2 converted" in printed
    assert "with the text parser" in printed

    assert cli.main(["corpus", "stats", str(pdfs)]) == 0
    assert "PDF guide:" in capsys.readouterr().out

    args = ["--corpus", str(regs), "--corpus", str(pdfs), "--qdrant", qdrant]
    assert cli.main(["index", "build", *args, "--model", "hashing-512"]) == 0
    regs_n = len((regs / "corpus.jsonl").read_text().splitlines())
    pdfs_n = len((pdfs / "corpus.jsonl").read_text().splitlines())
    assert f"indexed {regs_n + pdfs_n} chunks" in capsys.readouterr().out

    query = "how many business days to investigate an error notice"
    assert cli.main(["search", query, "--qdrant", qdrant, "-k", "1", "--part", "guide"]) == 0
    assert "[Prepaid Guide, p. 2]" in capsys.readouterr().out


def test_cli_rejects_bad_input(tmp_path, guide):
    with pytest.raises(SystemExit, match="no such file"):
        cli.main(["corpus", "pdf", str(tmp_path / "missing.pdf"), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="unknown PDF parser"):
        cli.main(["corpus", "pdf", str(guide), "--parser", "ocr", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="one PDF at a time"):
        cli.main(["corpus", "pdf", str(guide), str(guide), "--title", "T"])
    with pytest.raises(SystemExit, match="bad page range"):
        cli.main(["corpus", "pdf", str(guide), "--pages", "3-1", "--out", str(tmp_path / "o")])
