"""
CLI citations must show the page a reader sees in the PDF, not the loader's
zero-based index. PDFs are generated here and read by the real PDF loader.
"""
import copy

import pytest
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.constants import PageLabelStyle

from scripts.chat_cli import _preview_line, _print_options, _print_sources_list
from src.ingest.loaders.pdf_loader import load_pdfs_documents
from src.rag.formatting import collect_sources
from src.schemas import RetrievalOption


def _load_pdf(tmp_path, *, front_matter: int = 0) -> list[Document]:
    """12 pages; the first `front_matter` are i, ii, ... and the rest restart at 1."""
    writer = PdfWriter()
    for _ in range(12):
        writer.add_blank_page(width=72, height=72)
    if front_matter:
        writer.set_page_label(0, front_matter - 1, style=PageLabelStyle.LOWERCASE_ROMAN)
        writer.set_page_label(front_matter, 11, style=PageLabelStyle.DECIMAL, start=1)
    writer.write(tmp_path / "guide.pdf")

    docs = load_pdfs_documents(tmp_path)
    assert [d.metadata["page"] for d in docs] == list(range(12))
    return docs


@pytest.mark.parametrize(
    ("front_matter", "index", "expected"),
    [(0, 0, "1"), (0, 11, "12"), (3, 0, "i"), (3, 3, "1"), (3, 11, "9")],
)
def test_pdf_citation_shows_reader_page(tmp_path, capsys, front_matter, index, expected):
    doc = _load_pdf(tmp_path, front_matter=front_matter)[index]
    option = RetrievalOption(1, [doc], collect_sources([doc]), 0.5)

    _print_sources_list([doc], True)
    _print_sources_list([doc])
    _print_options([option])

    out = capsys.readouterr().out
    assert f"- [guide.pdf (pages: {expected})]\n" in out
    assert f"- [guide.pdf, (page {expected})]\n" in out
    assert f"  Pages: guide.pdf ({expected})\n" in out
    assert f"(guide.pdf, page {expected})\n" in out


@pytest.mark.parametrize("label", [None, "", "  "])
def test_pdf_without_usable_label_falls_back_to_one_based_index(label):
    doc = Document(
        page_content="x",
        metadata={"source": "/x/guide.pdf", "page": 0, "page_label": label},
    )
    assert _preview_line(doc) == "x (guide.pdf, page 1)"


def test_grouped_sources_keep_dedup_and_order(tmp_path, capsys):
    docs = _load_pdf(tmp_path, front_matter=3)
    _print_sources_list([docs[4], docs[0], docs[4]], True)
    assert capsys.readouterr().out == "- [guide.pdf (pages: i, 2)]\n"


@pytest.mark.parametrize(
    ("source", "page", "expected"),
    [("/x/a.md", None, "n/a"), ("/x/a.html", None, "n/a"), ("/x/a.html", 4, "4")],
)
def test_non_pdf_output_is_unchanged(capsys, source, page, expected):
    doc = Document(page_content="x", metadata={"source": source, "page": page})
    name = source.rsplit("/", 1)[-1]

    _print_sources_list([doc], True)
    assert capsys.readouterr().out == f"- [{name} (pages: {expected})]\n"
    assert _preview_line(doc) == f"x ({name}, page {expected})"


def test_rendering_leaves_source_metadata_untouched(tmp_path, capsys):
    docs = _load_pdf(tmp_path, front_matter=3)
    before = copy.deepcopy([d.metadata for d in docs])
    _print_sources_list(docs, True)
    assert [d.metadata for d in docs] == before


def _doc(source: str, text: str = "x", **meta) -> Document:
    return Document(page_content=text, metadata={"source": source, **meta})


def _render_all(capsys, docs: list[Document]) -> tuple[str, str, str]:
    """Output of the flat source list, grouped source list and ambiguity options."""
    outs = []
    for render in (
        lambda: _print_sources_list(docs),
        lambda: _print_sources_list(docs, True),
        lambda: _print_options([RetrievalOption(1, docs, collect_sources(docs), 0.5)]),
    ):
        render()
        outs.append(capsys.readouterr().out)
    return tuple(outs)


def test_unsafe_pdf_label_is_escaped_in_every_path(tmp_path, capsys):
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    prefix = "A\n- [fake.pdf]\r\x1b[2J\x07\x9b\u2028\u202e"
    writer.set_page_label(0, 0, style=PageLabelStyle.DECIMAL, prefix=prefix)
    writer.write(tmp_path / "guide.pdf")
    docs = load_pdfs_documents(tmp_path)
    assert docs[0].metadata["page_label"] == prefix + "1"

    shown = r"A\n- [fake.pdf]\r\x1b[2J\x07\x9b\u2028\u202e1"
    flat, grouped, options = _render_all(capsys, docs)
    assert flat == f"- [guide.pdf, (page {shown})]\n"
    assert grouped == f"- [guide.pdf (pages: {shown})]\n"
    assert f"  Pages: guide.pdf ({shown})\n" in options
    assert f"(guide.pdf, page {shown})\n" in options
    assert len(options.splitlines()) == 4
    assert all(ch == "\n" or ch.isprintable() for ch in flat + grouped + options)


def test_unsafe_filename_and_preview_text_are_escaped(capsys):
    docs = [_doc("/x/a\x1b[31m\n\udcff.pdf", "hi\x1b]0;t\x07", page=0)]
    shown = r"a\x1b[31m\n\udcff.pdf"
    flat, grouped, options = _render_all(capsys, docs)
    assert flat == f"- [{shown}, (page 1)]\n"
    assert grouped == f"- [{shown} (pages: 1)]\n"
    assert f"  Files: {shown}\n" in options
    assert rf"  Preview 1: hi\x1b]0;t\x07 ({shown}, page 1)" in options


def test_normal_unicode_is_preserved(capsys):
    docs = [_doc("/x/指南 é👩\u200d💻.pdf", "caf\u00e9 \ufb01", page=3, page_label="附錄-iv")]
    flat, _, options = _render_all(capsys, docs)
    assert flat == "- [指南 é👩\u200d💻.pdf, (page 附錄-iv)]\n"
    assert "Preview 1: caf\u00e9 \ufb01 (指南 é👩\u200d💻.pdf, page 附錄-iv)" in options


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"page": -1}, "n/a"),
        ({"page": True}, "n/a"),
        ({"page": False}, "n/a"),
        ({"page": 1.5}, "n/a"),
        ({"page": float("nan")}, "n/a"),
        ({"page": float("inf")}, "n/a"),
        ({"page": "abc"}, "n/a"),
        ({"page": None}, "n/a"),
        ({}, "n/a"),
        ({"page": 10, "total_pages": 10}, "n/a"),
        ({"page": 9, "total_pages": 10}, "10"),
        ({"page": 2.0}, "3"),
        # Unusable labels: fall back to a valid index, otherwise unavailable.
        ({"page": 4, "page_label": ["iv"]}, "5"),
        ({"page": 4, "page_label": True}, "5"),
        ({"page": 4, "page_label": 7}, "5"),
        ({"page": 4, "page_label": "\x1b\u200b"}, "5"),
        ({"page_label": {"n": 1}}, "n/a"),
        # A valid label does not need an index.
        ({"page_label": "iv"}, "iv"),
        ({"page": None, "page_label": "iv"}, "iv"),
    ],
)
def test_page_metadata_is_validated_in_every_path(capsys, meta, expected):
    flat, grouped, options = _render_all(capsys, [_doc("/x/guide.pdf", **meta)])
    assert flat == f"- [guide.pdf, (page {expected})]\n"
    assert grouped == f"- [guide.pdf (pages: {expected})]\n"
    assert f"  Pages: guide.pdf ({expected})\n" in options
    assert f"(guide.pdf, page {expected})\n" in options


@pytest.mark.parametrize("reverse", [False, True])
def test_same_basename_sources_keep_their_own_pages(capsys, reverse):
    docs = [
        _doc("/home/user/docs/a/guide.pdf", page=0, page_label="i"),
        _doc("/home/user/docs/b/guide.pdf", page=0, page_label="A-1"),
    ]
    if reverse:
        docs.reverse()
    flat, grouped, options = _render_all(capsys, docs)
    assert flat == "- [a/guide.pdf, (page i)]\n- [b/guide.pdf, (page A-1)]\n"
    assert grouped == "- [a/guide.pdf (pages: i)]\n- [b/guide.pdf (pages: A-1)]\n"
    assert "(a/guide.pdf, page i)\n" in options
    assert "(b/guide.pdf, page A-1)\n" in options
    assert "  Pages: a/guide.pdf (i), b/guide.pdf (A-1)\n" in options
    assert "/home/user" not in flat + grouped + options


def test_same_basename_is_distinguished_across_options(capsys):
    docs = [_doc("/r/a/v1/guide.pdf", page=0), _doc("/r/b/v1/guide.pdf", page=0)]
    _print_options([
        RetrievalOption(i, [d], collect_sources([d]), 0.5) for i, d in enumerate(docs, 1)
    ])
    out = capsys.readouterr().out
    assert "  Files: a/v1/guide.pdf\n  Pages: a/v1/guide.pdf (1)\n" in out
    assert "  Files: b/v1/guide.pdf\n  Pages: b/v1/guide.pdf (1)\n" in out


@pytest.mark.parametrize("mark", ["\u061c", "\u200e", "\u200f"])
def test_direction_marks_are_escaped_in_every_path(capsys, mark):
    shown = f"\\u{ord(mark):04x}"
    docs = [_doc(f"/x/g{mark}.pdf", f"t{mark}", page=0, page_label=f"{mark}iv")]
    flat, grouped, options = _render_all(capsys, docs)
    assert flat == f"- [g{shown}.pdf, (page {shown}iv)]\n"
    assert grouped == f"- [g{shown}.pdf (pages: {shown}iv)]\n"
    assert f"  Preview 1: t{shown} (g{shown}.pdf, page {shown}iv)\n" in options
    assert f"  Files: g{shown}.pdf\n  Pages: g{shown}.pdf ({shown}iv)\n" in options
    assert mark not in flat + grouped + options


@pytest.mark.parametrize("reverse", [False, True])
def test_option_pages_are_paired_with_their_source(capsys, reverse):
    docs = [
        _doc("/r/z/guide.pdf", page=0, page_label="i"),
        _doc("/r/a/guide.pdf", page=8, page_label="7"),
        _doc("/r/a/guide.pdf", page=9, page_label="8"),
        _doc("/r/notes.html", page=None),
    ]
    if reverse:
        docs.reverse()
    _, _, options = _render_all(capsys, docs)
    assert (
        "  Pages: a/guide.pdf (7), a/guide.pdf (8), z/guide.pdf (i), notes.html (n/a)\n"
    ) in options
