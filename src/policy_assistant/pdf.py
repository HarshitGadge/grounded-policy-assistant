"""Turn PDFs that aren't in eCFR, such as agency guidance, into citable chunks.

The regulations themselves come from eCFR as XML (see :mod:`policy_assistant.ecfr`),
which already marks every paragraph. Other documents people ask about, like a
compliance guide or a supervisory bulletin, are often only published as PDF. This
module reads them page by page and writes a corpus folder in the same layout as
``corpus build``, so ``index build`` can index it on its own or next to the regulations.

Two page converters turn a page into Markdown:

* ``text`` reads the PDF's own text layer with pypdfium2. It needs no model and is
  fast, but it has no headings or tables, and it gets nothing from a scanned page.
* ``docling`` runs IBM's Granite Docling V2 (``ibm-granite/granite-docling-v2-500m`` by
  default, Apache 2.0) on an image of the page. The model writes DocLang, which
  docling-core turns into Markdown with headings and tables. It is much slower,
  and IBM's examples run it on a GPU.

A chunk never crosses a page, so it can be cited by page, and it carries the closest
heading above it, even when that heading is on an earlier page. Each chunk is cited as
``<document title>, p. <page>, <heading>``.

Converting a page with the model is slow, so each page's Markdown is saved under
``pages/`` in the output folder and a rebuild with the same PDF and converter reads it
from there.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from . import __version__
from .chunk import DEFAULT_MAX_CHARS

DEFAULT_DOCLING_MODEL = "ibm-granite/granite-docling-v2-500m"
# The model card renders PDF pages at 144 DPI.
DEFAULT_DPI = 144
# Room for a dense page; the model card allows 16,384, which is slow on a CPU.
DEFAULT_MAX_NEW_TOKENS = 8192

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_IMAGE_PLACEHOLDER = re.compile(r"^<!--\s*image\s*-->$")
_SPACE = re.compile(r"[ \t]+")
_SLUG = re.compile(r"[^a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


class PageConverter(Protocol):
    """Turns one pypdfium2 page into Markdown. ``name`` goes into the manifest."""

    name: str

    def convert(self, page: Any) -> str: ...


def _pdfium():
    try:
        import pypdfium2
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            "reading PDFs needs pypdfium2: pip install 'grounded-policy-assistant[pdf]'"
        ) from err
    return pypdfium2


class TextLayerConverter:
    """The PDF's own text, as pypdfium2 reads it. No headings or tables."""

    name = "text"

    def convert(self, page: Any) -> str:
        textpage = page.get_textpage()
        try:
            text = textpage.get_text_bounded()
        finally:
            textpage.close()
        lines = [_SPACE.sub(" ", line).strip() for line in text.replace("\r", "").split("\n")]
        # A blank line in the text layer ends a paragraph; join the lines inside one.
        paragraphs, current = [], []
        for line in lines:
            if line:
                current.append(line)
            elif current:
                paragraphs.append(" ".join(current))
                current = []
        if current:
            paragraphs.append(" ".join(current))
        return "\n\n".join(paragraphs)


def doclang_to_markdown(doclang: str) -> str:
    """DocLang, as Granite Docling writes it, to Markdown through docling-core."""
    try:
        from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            "turning DocLang into Markdown needs docling-core: "
            "pip install 'grounded-policy-assistant[docling]'"
        ) from err
    document = DocLangDocDeserializer().deserialize_str(doclang)
    return document.export_to_markdown()


class GraniteDocling:
    """Granite Docling V2 through Hugging Face Transformers: a page image in, DocLang out.

    This follows the model card: the processor's chat template with the ``<doclang>``
    prompt, the density router that gives dense pages more vision tokens, greedy
    decoding, and decoding with special tokens kept (DocLang's tags are special tokens).
    The model is loaded on first use. It runs on a GPU when one is available and on the
    CPU otherwise, in bfloat16 on a GPU and float32 on the CPU.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_DOCLING_MODEL,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as err:  # pragma: no cover - depends on the environment
            raise ImportError(
                "Granite Docling needs transformers and torch: "
                "pip install 'grounded-policy-assistant[docling]'"
            ) from err
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        # Moved with .to() rather than device_map=, which would also need accelerate.
        model = AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=dtype)
        self._model = model.to(device).eval()

    def __call__(self, image: Any) -> str:
        if self._model is None:
            self._load()
        import torch

        model, processor = self._model, self._processor
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "<doclang>"},
                ],
            }
        ]

        def prepare(fine_route: bool = False):
            return processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"fine_route": fine_route},
            ).to(model.device, dtype=model.dtype)

        with torch.inference_mode():
            inputs = prepare()
            router = getattr(getattr(model, "model", None), "predict_fine_route", None)
            if (
                router is not None
                and router(inputs["pixel_values"], inputs["pixel_attention_mask"])[0]
            ):
                inputs = prepare(fine_route=True)
            output = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        doclang = processor.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False
        )
        eos = processor.tokenizer.eos_token
        return doclang.removesuffix(eos) if eos else doclang


class DoclingConverter:
    """Renders a page to an image and converts it with Granite Docling V2.

    ``generate`` takes a PIL image and returns DocLang. It defaults to
    :class:`GraniteDocling`; the tests pass a stand-in so they need no model.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_DOCLING_MODEL,
        dpi: int = DEFAULT_DPI,
        generate: Callable[[Any], str] | None = None,
        **model_options: Any,
    ):
        if dpi < 36:
            raise ValueError("dpi must be at least 36")
        self.name = f"docling:{model_id}"
        self.dpi = dpi
        self._generate = generate or GraniteDocling(model_id, **model_options)

    def convert(self, page: Any) -> str:
        image = page.render(scale=self.dpi / 72).to_pil().convert("RGB")
        return doclang_to_markdown(self._generate(image))


def make_converter(name: str, dpi: int = DEFAULT_DPI, **options: Any) -> PageConverter:
    """``text``, ``docling`` or ``docling:<Hugging Face model id>``."""
    kind, _, model = name.partition(":")
    if kind == "text" and not model:
        return TextLayerConverter()
    if kind == "docling":
        return DoclingConverter(model or DEFAULT_DOCLING_MODEL, dpi=dpi, **options)
    raise ValueError(f"unknown PDF parser {name!r}; use text, docling or docling:<model id>")


# ---------------------------------------------------------------------------- chunks


@dataclass
class Block:
    """A paragraph, list or table of a page's Markdown, under the closest heading."""

    heading: str
    text: str


def markdown_blocks(markdown: str, heading: str = "") -> tuple[list[Block], str]:
    """Split a page's Markdown into blocks, and return the heading in force at its end.

    ``heading`` is the one in force at the start of the page, so a page that continues
    a section keeps that section's heading. A table or list stays one block.
    """
    blocks: list[Block] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            blocks.append(Block(heading, "\n".join(current).strip()))
            current.clear()

    for raw in markdown.replace("\r", "").split("\n"):
        line = raw.rstrip()
        m = _HEADING.match(line.strip())
        if m:
            flush()
            heading = m.group(2).strip()
            continue
        if not line.strip() or _IMAGE_PLACEHOLDER.match(line.strip()):
            flush()
            continue
        # Table rows and list items that follow each other belong together; so do the
        # lines of one paragraph.
        current.append(line)
    flush()
    return [b for b in blocks if b.text], heading


def _split_long(text: str, max_chars: int) -> list[str]:
    """Cut text longer than ``max_chars`` at sentence ends, or hard if a sentence is longer."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def page_groups(blocks: Sequence[Block], max_chars: int) -> list[tuple[str, str]]:
    """Group a page's blocks into (heading, text) chunks of at most ``max_chars``.

    A chunk never mixes two headings, so it can be cited by the one it sits under.
    """
    groups: list[tuple[str, str]] = []
    heading, parts, size = None, [], 0
    for block in blocks:
        for piece in _split_long(block.text, max_chars):
            too_big = parts and size + 2 + len(piece) > max_chars
            if parts and (block.heading != heading or too_big):
                groups.append((heading or "", "\n\n".join(parts)))
                parts, size = [], 0
            heading = block.heading
            parts.append(piece)
            size += len(piece) + (2 if size else 0)
    if parts:
        groups.append((heading or "", "\n\n".join(parts)))
    return groups


def citation(document: str, page: int, heading: str) -> str:
    base = f"{document}, p. {page}"
    return f"{base}, {heading}" if heading else base


# ---------------------------------------------------------------------------- corpus


@dataclass
class PdfSource:
    """A PDF to add: its file, the title it is cited by, and the id ``--part`` filters on."""

    path: Path
    title: str = ""
    doc_id: str = ""


def slug(text: str) -> str:
    return _SLUG.sub("-", text.lower()).strip("-") or "document"


def parse_pages(spec: str | None, count: int) -> list[int]:
    """``"1-3,7"`` -> [1, 2, 3, 7] (1-based); None means every page."""
    if not spec:
        return list(range(1, count + 1))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        first, dash, last = part.partition("-")
        try:
            start = int(first)
            end = int(last) if dash else start
        except ValueError:
            raise ValueError(f"pages must look like 1-3,7, got {spec!r}") from None
        if start < 1 or end < start:
            raise ValueError(f"bad page range {part!r}")
        pages.update(range(start, min(end, count) + 1))
    if not pages:
        raise ValueError(f"no pages of {count} match {spec!r}")
    return sorted(pages)


def _pdf_title(pdf: Any, fallback: str) -> str:
    try:
        title = (pdf.get_metadata_dict().get("Title") or "").strip()
    except Exception:  # pragma: no cover - a damaged info dictionary
        title = ""
    return title or fallback


def _converter_dir(name: str) -> str:
    return slug(name.replace("/", "-"))


def build_pdf_chunks(
    source: PdfSource,
    converter: PageConverter,
    cache_dir: Path,
    max_chars: int = DEFAULT_MAX_CHARS,
    pages: str | None = None,
) -> tuple[list[dict], dict]:
    """One PDF's corpus records and its manifest entry."""
    pdfium = _pdfium()
    data = Path(source.path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    pdf = pdfium.PdfDocument(data)
    try:
        count = len(pdf)
        title = source.title or _pdf_title(pdf, Path(source.path).stem)
        doc_id = source.doc_id or slug(Path(source.path).stem)
        wanted = parse_pages(pages, count)
        page_cache = cache_dir / sha[:16] / _converter_dir(converter.name)
        records: list[dict] = []
        heading = ""
        converted = cached = 0
        for number in wanted:
            path = page_cache / f"page-{number:04d}.md"
            if path.exists():
                markdown = path.read_text(encoding="utf-8")
                cached += 1
            else:
                page = pdf[number - 1]
                try:
                    markdown = converter.convert(page)
                finally:
                    page.close()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(markdown, encoding="utf-8")
                converted += 1
            blocks, heading = markdown_blocks(markdown, heading)
            for position, (head, text) in enumerate(page_groups(blocks, max_chars)):
                cite = citation(title, number, head)
                key = f"{sha}\n{converter.name}\n{number}\n{position}\n{text}"
                records.append(
                    {
                        "_id": hashlib.sha256(key.encode()).hexdigest()[:16],
                        "title": cite,
                        "text": text,
                        "citation": cite,
                        "cfr_title": None,
                        "part": doc_id,
                        "section": head,
                        "heading": head,
                        "paragraphs": [],
                        "date": "",
                        "source": "pdf",
                        "document": title,
                        "page": number,
                    }
                )
    finally:
        pdf.close()
    entry = {
        "file": Path(source.path).name,
        "title": title,
        "doc_id": doc_id,
        "sha256": sha,
        "pages": count,
        "pages_read": len(wanted),
        "pages_converted": converted,
        "pages_cached": cached,
        "chunks": len(records),
    }
    return records, entry


def build_pdf_corpus(
    out_dir: str | Path,
    sources: Iterable[PdfSource],
    converter: PageConverter,
    max_chars: int = DEFAULT_MAX_CHARS,
    pages: str | None = None,
) -> dict:
    """Write ``corpus.jsonl`` and ``manifest.json`` for ``sources`` into ``out_dir``.

    The records have the same fields as the eCFR corpus, so ``index build`` reads them,
    plus ``source: "pdf"``, ``document`` and ``page``. ``part`` holds the document's id,
    so ``--part <doc id>`` searches only that document.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sources = list(sources)
    if not sources:
        raise ValueError("no PDFs given")
    ids = [s.doc_id or slug(Path(s.path).stem) for s in sources]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two PDFs share a document id: {sorted(ids)}; pass --doc-id")
    records: list[dict] = []
    documents: list[dict] = []
    for source in sources:
        recs, entry = build_pdf_chunks(source, converter, out / "pages", max_chars, pages)
        if not recs:
            raise ValueError(f"no text found in {source.path} with the {converter.name} parser")
        records.extend(recs)
        documents.append(entry)
    seen: set[str] = set()
    for r in records:
        if r["_id"] in seen:
            raise ValueError(f"duplicate chunk id {r['_id']} ({r['citation']})")
        seen.add(r["_id"])
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "source": "PDF documents",
        "parser": converter.name,
        "max_chars": max_chars,
        "builder": f"grounded-policy-assistant {__version__}",
        "documents": documents,
        "chunks": len(records),
        "characters": sum(len(r["title"]) + 1 + len(r["text"]) for r in records),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
