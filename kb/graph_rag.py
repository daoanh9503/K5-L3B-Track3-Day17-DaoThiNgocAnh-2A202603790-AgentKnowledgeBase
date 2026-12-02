
"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}
HUB_DEGREE = 40
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()

    normalized_question = canon(question)
    found = []

    # 1. Match Symbol / Entity labels, preferring longer labels.
    candidates = []

    for node, data in g.nodes(data=True):
        node_type = data.get("type", data.get("kind", ""))

        # Only consider Symbol and Entity nodes.
        if str(node_type).lower() not in {"symbol", "entity"}:
            continue

        label = data.get("label", "")
        normalized_label = canon(label)

        if not normalized_label:
            continue

        # Avoid noisy single-word matches.
        if len(normalized_label.split()) == 1 and len(normalized_label) < 4:
            continue

        candidates.append((node, normalized_label))

    # Match longer labels first, e.g. "map mode" before "map".
    candidates.sort(key=lambda item: len(item[1]), reverse=True)

    for node, label in candidates:
        pattern = r"(?<!\w)" + re.escape(label) + r"(?!\w)"

        if re.search(pattern, normalized_question):
            if node not in found:
                found.append(node)

    # 2. Add BM25 page seeds.
    retriever = get_retriever()

    chunks = retriever.search(question, k_pages)

    for chunk in chunks:
        page_node = f"page:{chunk['slug']}"

        if page_node in g and page_node not in found:
            found.append(page_node)

    return found


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions.

    Ignore structural relations and do not expand through hub nodes,
    except when the node is one of the original seeds.

    Returns:
        visited: set of visited node IDs
        traversed: list of (u, v, data) edges, each edge once.
    """
    visited = set(start)
    traversed = []

    # Queue stores (node, current_depth).
    queue = deque((node, 0) for node in start)

    # Keep track of edges to avoid duplicates.
    seen_edges = set()

    seed_nodes = set(start)

    while queue:
        current, depth = queue.popleft()

        # Do not expand beyond the requested number of hops.
        if depth >= hops:
            continue

        # Hub nodes may be reached but should not be expanded further.
        # Original seeds are always allowed to expand.
        if current not in seed_nodes and g.degree(current) > HUB_DEGREE:
            continue

        # Collect both outgoing and incoming edges.
        adjacent_edges = (
            list(g.out_edges(current, data=True))
            + list(g.in_edges(current, data=True))
        )

        for u, v, data in adjacent_edges:

            relation = data.get("relation", "")

            # Skip structural relationships.
            if relation in SKIP_RELATIONS:
                continue

            edge_key = (u, v, relation)

            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                traversed.append((u, v, data))

            # Find the opposite endpoint.
            neighbor = v if u == current else u

            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))

    return (
        {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5)
        + len(words & question_tokens)
    )


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context.

    Returns:
        context text
        page slugs used
    """
    question_tokens = set(tokenize(question))

    # 1. Keep meaningful edges and rank them.
    meaningful_relations = {
        "RELATED",
        "LINKS_TO",
        "MENTIONS",
    }

    scored_edges = []

    for u, v, data in edges:
        relation = data.get("relation", "")
        layer = data.get("layer", "")

        # Keep semantic LLM edges or selected meaningful relations.
        if layer != "llm" and relation not in meaningful_relations:
            continue

        score = _edge_score(data, question_tokens, g, u, v)

        scored_edges.append((score, u, v, data))

    # Highest-scoring facts first.
    scored_edges.sort(key=lambda item: item[0], reverse=True)

    scored_edges = scored_edges[:MAX_FACTS]

    # 2. Format graph facts and count cited pages.
    fact_lines = []
    page_counts = {}

    for score, u, v, data in scored_edges:
        relation = data.get("relation", "RELATED")
        source = data.get("source", "unknown")
        evidence = data.get("evidence", "")

        fact = (
            f"{_label(g, u)} -[{relation}]-> {_label(g, v)} "
            f"[{source}]"
        )

        if evidence:
            fact += f' "{evidence}"'

        fact_lines.append(fact)

        # Count pages appearing in the facts.
        if str(source).startswith("page:"):
            slug = str(source).removeprefix("page:")
            page_counts[slug] = page_counts.get(slug, 0) + 1
        elif source and source != "unknown":
            page_counts[source] = page_counts.get(source, 0) + 1

    # 3. Add reached pages even if they do not appear in a fact.
    reached_pages = {
        node.removeprefix("page:")
        for node in nodes
        if node.startswith("page:")
    }

    # Sort by fact frequency, then alphabetically for deterministic output.
    ranked_pages = sorted(
        reached_pages,
        key=lambda slug: (-page_counts.get(slug, 0), slug)
    )[:MAX_PAGES]

    # 4. Retrieve the best BM25 chunk for each selected page.
    retriever = get_retriever()

    passages = []

    for slug in ranked_pages:
        chunks = retriever.search(question, 20)

        # Keep only chunks belonging to the current page.
        page_chunks = [
            chunk for chunk in chunks
            if chunk.get("slug") == slug
        ]

        if not page_chunks:
            continue

        # The retriever returns chunks in relevance order.
        best_chunk = page_chunks[0]

        passages.append(
            f"[{slug}] {best_chunk['text']}"
        )

    # 5. Combine graph facts and textual passages.
    context_parts = []

    if fact_lines:
        context_parts.append(
            "KNOWLEDGE GRAPH FACTS:\n"
            + "\n".join(fact_lines)
        )

    if passages:
        context_parts.append(
            "RELEVANT DOCUMENT PASSAGES:\n"
            + "\n\n".join(passages)
        )

    context = "\n\n".join(context_parts)

    return context, [slug for slug in ranked_pages if any(
        chunk.get("slug") == slug
        for chunk in retriever.search(question, 20)
    )]


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()

    start = seeds(question, g)

    nodes, edges = expand(g, start, hops)

    context, pages = textualize(g, question, nodes, edges)

    if hybrid:
        extra = [
            c for c in get_retriever().search(question, 4)
            if c["slug"] not in pages
        ]

        context += "\n\n" + "\n\n".join(
            f"[{c['slug']}] {c['text']}" for c in extra
        )

        pages += list(dict.fromkeys(c["slug"] for c in extra))

    return {
        "answer": generate(question, context),
        "pages": pages,
        "seeds": start[:10],
        "subgraph": {
            "nodes": len(nodes),
            "edges": len(edges)
        },
        "context_tokens": llm.approx_tokens(context)
    }


# --------------------------------------------------------------------------- related
def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()

    key = canon(entity)

    nodes = [
        n for n, d in g.nodes(data=True)
        if canon(d.get("label", "")) == key
    ]

    out = []

    for n in nodes:
        adjacent_edges = (
            list(g.out_edges(n, data=True))
            + list(g.in_edges(n, data=True))
        )

        for u, v, d in adjacent_edges:
            if d.get("layer") == "llm":
                out.append(
                    f"{_label(g, u)} -[{d['relation']}]-> "
                    f"{_label(g, v)}  [{d['source']}]"
                )

    return sorted(set(out))


# --------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")

    args = ap.parse_args()

    if args.related:
        print(
            "\n".join(related(args.related))
            or "(no semantic edges: did you build with the LLM layer?)"
        )
    else:
        q = " ".join(args.question) or (
            "Can I use the 3D view together with map mode?"
        )

        out = answer(q, hybrid=args.hybrid)

        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))

        print(
            "seeds:", out["seeds"],
            "| subgraph:", out["subgraph"]
        )
