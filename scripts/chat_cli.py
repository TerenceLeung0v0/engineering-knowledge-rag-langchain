from pathlib import Path
from collections import defaultdict
from langchain_core.documents import Document

from src.startup_checks import ensure_project_dirs, check_vectorstore_ready
from src.schemas import RetrievalOption, RetrievalStatusEnum
from src.rag.chain import build_rag_chain
from src.rag.formatting import normalize_page

import operator
import re

_WS_RE = re.compile(r"\s+")
# Control characters, line/paragraph separators, direction controls, lone surrogates
_UNSAFE_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069\ud800-\udfff]"
)

def _escape_unsafe(text: str) -> str:
    return _UNSAFE_RE.sub(
        lambda m: m.group().encode("unicode_escape").decode("ascii"),
        text
    )

def _truncate_text(
    text: str,
    max_chars: int=140
) -> str:
    snippet = _WS_RE.sub(" ", (text or "").strip())
    
    if len(snippet) <= max_chars:
        return snippet
    
    return snippet[: max_chars - 1] + "…"

def _source_path(doc: Document) -> Path:
    return Path(str((doc.metadata or {}).get("source") or "unknown"))

def _source_names(docs: list[Document]) -> dict[Path, str]:
    """
    Display name per source path: the basename, plus only as many parent
    directories as needed to tell apart sources sharing that basename.
    """
    paths = {_source_path(doc) for doc in docs}
    names: dict[Path, str] = {}

    for path in paths:
        depth = 1
        while depth < len(path.parts) and any(
            other.parts[-depth:] == path.parts[-depth:]
            for other in paths if other != path
        ):
            depth += 1
        names[path] = _escape_unsafe(str(Path(*path.parts[-depth:])))

    return names

def _non_negative_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    try:
        number = operator.index(value)
    except TypeError:
        return None

    return number if number >= 0 else None

def _display_page(doc: Document) -> str:
    """
    Page as a reader sees it. PDF loader metadata "page" is a zero-based index;
    "page_label" is the number shown by PDF viewers (e.g. "iv", "617").
    Returns "n/a" when the metadata does not establish a page.
    """
    meta = doc.metadata or {}
    if _source_path(doc).suffix.lower() != ".pdf":
        return _escape_unsafe(str(normalize_page(meta.get("page"))))

    label = meta.get("page_label")
    if isinstance(label, str) and any(c.isprintable() and not c.isspace() for c in label):
        return _escape_unsafe(label.strip())

    index = _non_negative_int(meta.get("page"))
    total = _non_negative_int(meta.get("total_pages"))
    if index is None or (total is not None and index >= total):
        return "n/a"

    return str(index + 1)

def _display_sources(
    docs: list[Document],
    *, names: dict[Path, str] | None=None
) -> list[tuple[str, str]]:
    """
    Unique (source name, page) pairs, ordered by filename, source and page.
    """
    names = names or _source_names(docs)
    ordered = sorted(docs, key=lambda doc: (
        _source_path(doc).name,
        str(_source_path(doc)),
        str(normalize_page((doc.metadata or {}).get("page"))),
        _display_page(doc),
    ))

    return list(dict.fromkeys(
        (names[_source_path(doc)], _display_page(doc)) for doc in ordered
    ))

def _preview_line(
    doc: Document,
    *, max_chars: int=140,
    names: dict[Path, str] | None=None
) -> str:
    src = (names or _source_names([doc]))[_source_path(doc)]
    page = _display_page(doc)
    text = _truncate_text(
        doc.page_content,
        max_chars=max_chars
    )
    
    return f"{_escape_unsafe(text)} ({src}, page {page})"

def _top_previews(
    option: RetrievalOption,
    *, max_chars: int=140,
    names: dict[Path, str] | None=None
) -> tuple[str, str]:
    if not option.docs:
        return "", ""
    
    p1 = _preview_line(
        option.docs[0],
        max_chars=max_chars,
        names=names
    )

    p2 = _preview_line(
        option.docs[1],
        max_chars=max_chars,
        names=names
    ) if len(option.docs) >= 2 else ""
    
    return p1, p2

def _to_similarity_score(l2_distance: float) -> float:
    """
    UI-only score. Monotonic transform of L2 distance.
    Higher is better.
    """
    safe_l2 = max(0.0, float(l2_distance))
    
    return 100.0 / (1.0 + safe_l2)

def _print_options(options: list[RetrievalOption]) -> None:
    # Named across all options so that same-named files stay distinguishable
    names = _source_names([doc for option in options for doc in option.docs])

    for option in options:
        pages = ", ".join(
            f"{filename} ({page})"
            for filename, page in _display_sources(option.docs, names=names)
        )
        files = sorted(set(names[_source_path(doc)] for doc in option.docs))
        score = _to_similarity_score(option.best_l2)
        
        p1, p2 = _top_previews(
            option,
            max_chars=140,
            names=names
        )
        
        print(f"- Option {option.option_id}: best_l2={option.best_l2:.3f}, score={score:.1f}")
        if p1:
            print(f"  Preview 1: {p1}")
        if p2:
            print(f"  Preview 2: {p2}")            
            
        print(f"  Files: {', '.join(files)}")  
        print(f"  Pages: {pages}")

def _print_sources_list(
    docs: list[Document],
    group: bool=False
) -> None:
    sources = _display_sources(docs)

    if not sources:
        print("- (none)")
        return

    if group:
        grouped = defaultdict(list)
        for filename, page in sources:
            grouped[filename].append(page)

        for filename, pages in grouped.items():
            pages_str = ", ".join(pages)
            print(f"- [{filename} (pages: {pages_str})]")        
    else:
        for filename, page in sources:
            print(f"- [{filename}, (page {page})]")

def main():
    ensure_project_dirs()
    check_vectorstore_ready()    
    
    chain = build_rag_chain()
    print("Engineering Knowledge RAG (type 'exit' to quit)\n")

    while True:
        question = input(">> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = chain.invoke({"input": question})
        options = result.get("options")
        
        if result.get("status") == RetrievalStatusEnum.AMBIGUOUS.value and options:
            print("\nAmbiguous Options:")
            _print_options(options)
            
            valid_opt_ids = {opt.option_id for opt in options}
            valid_ids_str = ", ".join(str(i) for i in sorted(valid_opt_ids))
            choice = input(f"\nChoose option ({valid_ids_str}), or 0 to cancel: ").strip()
            
            if choice == "0":
                continue
            if not choice.isdigit():
                print("Invalid input. Cancelled.")
                continue
            
            selected = int(choice)
            if selected not in valid_opt_ids:
                print("Invalid option. Cancelled.")
                continue
            
            print(f"\nSelected option: {selected}\n")
            
            result = chain.invoke({
                "input": question,
                "selected_option": selected,
                "options": options,
            })
       
        docs = result.get("source_documents", [])

        print("\nAnswer:")
        print(result.get("answer", ""))

        if docs:
            print("\nSources:")
            _print_sources_list(docs, True)

        print("\n" + "-" * 60 + "\n")

if __name__ == "__main__":
    main()
