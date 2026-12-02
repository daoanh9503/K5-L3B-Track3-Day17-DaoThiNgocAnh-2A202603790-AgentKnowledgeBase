"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb."""

    lines = page["markdown"].splitlines()
    page_title = page["title"]

    chunks = []
    heading_path = []
    body_lines = []

    in_code_fence = False
    fence_marker = None

    def flush_section():
        nonlocal body_lines

        # Remove empty lines at the beginning and end
        body = "\n".join(body_lines).strip()
        body_lines = []

        # Skip sections with empty body
        if not body:
            return

        # Build breadcrumb: page title + current heading path
        breadcrumb = " > ".join([page_title] + heading_path)

        # Split long sections into paragraphs
        paragraphs = [
            p.strip()
            for p in body.split("\n\n")
            if p.strip()
        ]

        pieces = []
        current_piece = ""

        for paragraph in paragraphs:
            if not current_piece:
                current_piece = paragraph
            elif len(current_piece) + 2 + len(paragraph) <= max_chars:
                current_piece += "\n\n" + paragraph
            else:
                pieces.append(current_piece)
                current_piece = paragraph

        if current_piece:
            pieces.append(current_piece)

        # Build chunks with breadcrumb
        for piece in pieces:
            chunk_text = breadcrumb + "\n\n" + piece
            chunks.append(_chunk(page, len(chunks), breadcrumb, chunk_text))

    for line in lines:
        stripped = line.strip()

        # Detect code fences (``` or ~~~)
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]

            if not in_code_fence:
                in_code_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_code_fence = False
                fence_marker = None

            body_lines.append(line)
            continue

        # Headings inside code fences are treated as normal text
        if in_code_fence:
            body_lines.append(line)
            continue

        # Detect Markdown headings: ## Foo, ### Bar, ...
        heading_match = re.match(r"^(#{2,6})\s+(.+?)\s*#*\s*$", stripped)

        if heading_match:
            # Save the previous section
            flush_section()

            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()

            # Remove headings at the same or deeper level
            heading_path = heading_path[:level - 2]

            # Add the current heading
            heading_path.append(heading_text)

        else:
            body_lines.append(line)

    # Save the final section
    flush_section()

    return chunks


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
