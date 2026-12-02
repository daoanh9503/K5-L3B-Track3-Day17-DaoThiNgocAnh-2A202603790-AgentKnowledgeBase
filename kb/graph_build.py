
"""Part 5 — Build a knowledge graph in three layers."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages


ENTITY_TYPES = [
    "Feature", "Method", "Option", "Event",
    "Library", "Mode", "Component", "Value",
]

RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}

TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.

Allowed entity types: {", ".join(ENTITY_TYPES)}.

Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}

Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}

Rules:
- At most 12 triples, most important first.
- Use canonical names: API calls as written in the docs without parentheses
  (chart.layout, GraphNexus.mode).
- Options by name (selfLinks).
- Features by their page name (map mode, 3D view, PDF export).
- Skip anything not stated on the page.
"""


# --------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------

def canon(name: str) -> str:
    """Normalise an entity name to a node id."""
    name = re.sub(r"[`'\"]", "", str(name)).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(
    evidence: str,
    page_text: str,
    min_overlap: float = 0.7,
) -> bool:
    """Check whether evidence occurs in the page."""

    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()

    ev = norm(evidence)
    page = norm(page_text)

    if len(ev) < 8:
        return False

    if ev in page:
        return True

    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))

    return (
        bool(words)
        and sum(w in page_words for w in words) / len(words) >= min_overlap
    )


def _page_text(page: dict) -> str:
    """Get the text content of a crawled page."""

    for key in ("markdown", "content", "text", "body"):
        value = page.get(key)
        if isinstance(value, str) and value.strip():
            return value

    return ""


def _get_symbols(page: dict) -> list:
    """Read API symbols from crawl metadata."""

    for key in ("symbols", "api_symbols", "apis", "methods"):
        value = page.get(key)
        if isinstance(value, list):
            return value

    return []


def _symbol_info(item) -> tuple[str, str] | None:
    """
    Convert symbol metadata into (symbol_name, object_name).

    Supports:
      "Chart.load"
      {"name": "Chart.load"}
      {"symbol": "Chart.load", "object": "Chart"}
    """

    if isinstance(item, str):
        name = item.strip()
        object_name = name.split(".", 1)[0] if "." in name else ""

    elif isinstance(item, dict):
        name = (
            item.get("name")
            or item.get("symbol")
            or item.get("api")
            or item.get("label")
            or ""
        )

        object_name = (
            item.get("object")
            or item.get("class")
            or item.get("parent")
            or ""
        )

        name = str(name).strip()
        object_name = str(object_name).strip()

        if not object_name and "." in name:
            object_name = name.split(".", 1)[0]

    else:
        return None

    if not name:
        return None

    return name, object_name


def _link_slug(link) -> str | None:
    """Extract a page slug from a link value."""

    if isinstance(link, str):
        return link.strip() or None

    if isinstance(link, dict):
        for key in ("slug", "target", "page", "href", "url"):
            value = link.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return None


def _parse_json_array(response) -> list:
    """Parse a JSON array from an LLM response."""

    if hasattr(response, "text"):
        response = response.text

    if isinstance(response, dict):
        data = response
    else:
        text = str(response).strip()

        # Remove Markdown code fences if present.
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        # Extract the JSON array if the model adds extra text.
        start = text.find("[")
        end = text.rfind("]")

        if start == -1 or end == -1 or end < start:
            return []

        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return []

    return data if isinstance(data, list) else []


# --------------------------------------------------------------------
# (a) Deterministic layer
# --------------------------------------------------------------------

def deterministic_layer(
    g: nx.MultiDiGraph,
    pages: list[dict],
) -> None:
    """
    Add deterministic nodes and edges.

    Node IDs:
      page:<slug>
      section:<name>
      sym:<symbol>
      obj:<object>

    Edges:
      IN_SECTION, NEXT, LINKS_TO, MENTIONS, MEMBER_OF
    """

    page_slugs = {
        str(page["slug"])
        for page in pages
        if page.get("slug")
    }

    # Create page nodes and section nodes.
    for page in pages:
        slug = str(page["slug"])
        title = page.get("title") or slug
        section = page.get("section") or "Uncategorized"

        page_id = f"page:{slug}"
        section_id = f"section:{section}"

        g.add_node(
            page_id,
            type="Page",
            label=title,
            title=title,
            section=section,
        )

        g.add_node(
            section_id,
            type="Section",
            label=section,
        )

        g.add_edge(
            page_id,
            section_id,
            relation="IN_SECTION",
            layer="deterministic",
            source=slug,
        )

    # NEXT edges.
    # Use explicit next metadata when available.
    # Otherwise, use the order returned by load_pages().
    for index, page in enumerate(pages):
        slug = str(page["slug"])
        next_value = page.get("next")

        if next_value is None and index + 1 < len(pages):
            next_value = pages[index + 1]["slug"]

        if isinstance(next_value, dict):
            next_slug = _link_slug(next_value)
        else:
            next_slug = _link_slug(next_value)

        if next_slug and next_slug in page_slugs:
            g.add_edge(
                f"page:{slug}",
                f"page:{next_slug}",
                relation="NEXT",
                layer="deterministic",
                source=slug,
            )

    # LINKS_TO edges.
    for page in pages:
        slug = str(page["slug"])
        links = page.get("links", [])

        if not isinstance(links, list):
            continue

        for link in links:
            target_slug = _link_slug(link)

            if target_slug and target_slug in page_slugs:
                g.add_edge(
                    f"page:{slug}",
                    f"page:{target_slug}",
                    relation="LINKS_TO",
                    layer="deterministic",
                    source=slug,
                )

    # MENTIONS and MEMBER_OF edges.
    for page in pages:
        slug = str(page["slug"])
        page_id = f"page:{slug}"

        for item in _get_symbols(page):
            info = _symbol_info(item)

            if info is None:
                continue

            symbol_name, object_name = info

            symbol_id = f"sym:{symbol_name}"

            g.add_node(
                symbol_id,
                type="Symbol",
                label=symbol_name,
            )

            g.add_edge(
                page_id,
                symbol_id,
                relation="MENTIONS",
                layer="deterministic",
                source=slug,
            )

            if object_name:
                object_id = f"obj:{object_name}"

                g.add_node(
                    object_id,
                    type="Object",
                    label=object_name,
                )

                g.add_edge(
                    symbol_id,
                    object_id,
                    relation="MEMBER_OF",
                    layer="deterministic",
                    source="api",
                )


# --------------------------------------------------------------------
# (b) LLM layer
# --------------------------------------------------------------------

def extract_triples(page: dict) -> list[dict]:
    """
    Extract ontology-constrained triples from one page.

    Only valid triples are returned:
      - relation must be in RELATIONS
      - head and tail must be non-empty
      - both types must be in ENTITY_TYPES
      - evidence must pass evidence_ok()

    Unknown entity types become Feature.
    """

    slug = str(page["slug"])
    title = page.get("title", slug)
    section = page.get("section", "")
    page_text = _page_text(page)

    if not page_text.strip():
        return []

    prompt = f"""
Page title: {title}
Page slug: {slug}
Section: {section}

Page content:
\"\"\"
{page_text[:12000]}
\"\"\"

Extract important factual relationships from this page.
Return a JSON array only.
"""

    # Assumes the project's llm.chat API accepts this signature.
    response = llm.chat(
        prompt,
        system=EXTRACT_SYSTEM,
        tier="strong",
    )

    raw_triples = _parse_json_array(response)

    valid_triples = []

    for item in raw_triples:
        if not isinstance(item, dict):
            continue

        head = str(item.get("head", "")).strip()
        tail = str(item.get("tail", "")).strip()
        relation = str(item.get("relation", "")).strip()
        evidence = str(item.get("evidence", "")).strip()

        if not head or not tail:
            continue

        if relation not in RELATIONS:
            continue

        if not evidence_ok(evidence, page_text):
            continue

        head_type = str(item.get("head_type", "Feature")).strip()
        tail_type = str(item.get("tail_type", "Feature")).strip()

        if head_type not in ENTITY_TYPES:
            head_type = "Feature"

        if tail_type not in ENTITY_TYPES:
            tail_type = "Feature"

        valid_triples.append({
            "head": head,
            "head_type": head_type,
            "relation": relation,
            "tail": tail,
            "tail_type": tail_type,
            "evidence": evidence,
            "source": slug,
        })

        if len(valid_triples) >= 12:
            break

    return valid_triples


def llm_layer(
    g: nx.MultiDiGraph,
    pages: list[dict],
) -> list[dict]:
    """Extract triples, cache them, and add LLM edges to the graph."""

    cached: dict[str, list] = {}

    done_file = config.OUT / "triples_done.json"

    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            try:
                row = json.loads(line)
                cached.setdefault(row["source"], []).append(row)
            except (json.JSONDecodeError, KeyError):
                continue

        if done_file.exists():
            done = set(json.loads(done_file.read_text(encoding="utf-8")))
        else:
            done = set(cached)
    else:
        done = set()

    todo = [
        page for page in pages
        if page["slug"] not in done
    ]

    if todo:
        print(
            f"  extracting triples from {len(todo)} pages "
            f"with {config.WORKERS} workers ..."
        )

        with TRIPLE_FILE.open("a", encoding="utf-8") as file:
            for page, triples in zip(
                todo,
                llm.imap(extract_triples, todo),
            ):
                slug = page["slug"]

                cached[slug] = triples
                done.add(slug)

                for triple in triples:
                    file.write(
                        json.dumps(triple, ensure_ascii=False) + "\n"
                    )

        done_file.write_text(
            json.dumps(sorted(done)),
            encoding="utf-8",
        )

    # Map deterministic symbols to their existing graph node IDs.
    symbols = {
        canon(data["label"]): node
        for node, data in g.nodes(data=True)
        if data.get("type") == "Symbol"
    }

    triples = [
        triple
        for page in pages
        for triple in cached.get(page["slug"], [])
    ]

    for triple in triples:
        node_ids = []

        for name, entity_type in (
            (triple["head"], triple["head_type"]),
            (triple["tail"], triple["tail_type"]),
        ):
            key = canon(name)

            # Reuse Symbol node when the names match.
            node_id = symbols.get(key) or f"ent:{key}"

            if node_id not in g:
                g.add_node(
                    node_id,
                    type=entity_type,
                    label=name,
                )

            node_ids.append(node_id)

        g.add_edge(
            node_ids[0],
            node_ids[1],
            relation=triple["relation"],
            layer="llm",
            source=triple["source"],
            evidence=triple["evidence"],
        )

    return triples


# --------------------------------------------------------------------
# (c) Derived layer
# --------------------------------------------------------------------

def derived_layer(
    g: nx.MultiDiGraph,
    min_shared: int = 2,
) -> None:
    """
    Add:
      1. Entity -MENTIONED_IN-> Page
      2. Page -RELATED-> Page

    RELATED is based on shared concepts.

    Concepts of a page:
      - targets of its MENTIONS edges
      - sources of MENTIONED_IN edges into that page
    """

    # Step 1: MENTIONED_IN from every LLM edge endpoint to its source page.
    mentioned_pairs = set()

    # list(): we add edges inside the loop, so iterate over a snapshot
    for source, target, data in list(g.edges(data=True)):
        if data.get("layer") != "llm":
            continue

        page_slug = data.get("source")
        if not page_slug:
            continue

        page_id = f"page:{page_slug}"

        if page_id not in g:
            continue

        for entity in (source, target):
            pair = (entity, page_id)

            if pair in mentioned_pairs:
                continue

            mentioned_pairs.add(pair)

            g.add_edge(
                entity,
                page_id,
                relation="MENTIONED_IN",
                layer="derived",
                source="derived",
            )

    # Step 2: Build concept sets for each page.
    concepts = defaultdict(set)

    for source, target, data in g.edges(data=True):
        relation = data.get("relation")

        # Page -> Symbol
        if relation == "MENTIONS":
            concepts[source].add(target)

        # Entity -> Page
        elif relation == "MENTIONED_IN":
            concepts[target].add(source)

    # Step 3: Add RELATED edges for pages with shared concepts.
    page_nodes = sorted(concepts)

    for index, page_a in enumerate(page_nodes):
        for page_b in page_nodes[index + 1:]:
            shared = concepts[page_a] & concepts[page_b]
            weight = len(shared)

            if weight < min_shared:
                continue

            g.add_edge(
                page_a,
                page_b,
                relation="RELATED",
                layer="derived",
                weight=weight,
                source="derived",
            )

            g.add_edge(
                page_b,
                page_a,
                relation="RELATED",
                layer="derived",
                weight=weight,
                source="derived",
            )


# --------------------------------------------------------------------
# Stretch: Similar layer
# --------------------------------------------------------------------

def similar_layer(
    g: nx.MultiDiGraph,
    min_jaccard: float = 0.5,
    min_pages: int = 3,
) -> int:
    """
    Add SIMILAR_TO edges between same-type entities.

    Two entities are similar when:
      - they have the same type
      - each appears on at least min_pages pages
      - Jaccard similarity >= min_jaccard

    Returns the number of similar pairs.
    """

    # pages(entity) = pages mentioning the entity deterministically
    #                 union pages linked by MENTIONED_IN.
    entity_pages = defaultdict(set)

    for source, target, data in g.edges(data=True):
        relation = data.get("relation")

        if relation == "MENTIONS":
            # Page -> Entity
            entity_pages[target].add(source)

        elif relation == "MENTIONED_IN":
            # Entity -> Page
            entity_pages[source].add(target)

    # Group entities by their node type.
    groups = defaultdict(list)

    for node, data in g.nodes(data=True):
        node_type = data.get("type")

        if node_type not in ("Symbol", *ENTITY_TYPES):
            continue

        pages = entity_pages.get(node, set())

        if len(pages) >= min_pages:
            groups[node_type].append(node)

    similar_pairs = 0

    # Compare pairs within the same entity type.
    for entity_type, nodes in groups.items():
        nodes = sorted(nodes)

        for index, node_a in enumerate(nodes):
            for node_b in nodes[index + 1:]:
                pages_a = entity_pages[node_a]
                pages_b = entity_pages[node_b]

                union = pages_a | pages_b
                intersection = pages_a & pages_b

                if not union:
                    continue

                jaccard = len(intersection) / len(union)

                if jaccard < min_jaccard:
                    continue

                weight = round(jaccard, 2)

                g.add_edge(
                    node_a,
                    node_b,
                    relation="SIMILAR_TO",
                    layer="similar",
                    weight=weight,
                    source="similar",
                )

                g.add_edge(
                    node_b,
                    node_a,
                    relation="SIMILAR_TO",
                    layer="similar",
                    weight=weight,
                    source="similar",
                )

                similar_pairs += 1

    return similar_pairs


# --------------------------------------------------------------------
# Build
# --------------------------------------------------------------------

def build(
    use_llm: bool = True,
    limit: int | None = None,
    similar: bool = False,
) -> tuple[nx.MultiDiGraph, dict]:

    all_pages = load_pages()
    pages = all_pages[:limit] if limit else all_pages

    g = nx.MultiDiGraph()

    llm.reset_usage()

    # Layer (a): deterministic.
    deterministic_layer(g, pages)

    # Layer (b): LLM.
    if use_llm:
        llm_layer(g, pages)

    # Layer (c): derived.
    derived_layer(g)

    # Optional stretch layer.
    if similar:
        similar_layer(g)

    usage = llm.reset_usage()

    save(g)

    stats = {
        "nodes": g.number_of_nodes(),
        "edges": g.number_of_edges(),

        "node_types": dict(
            Counter(
                data.get("type")
                for _, data in g.nodes(data=True)
            ).most_common()
        ),

        "relations": dict(
            Counter(
                data["relation"]
                for *_, data in g.edges(data=True)
            ).most_common()
        ),

        "calls": usage.calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "llm_seconds": round(usage.seconds, 1),
        "cost_usd": round(usage.cost_usd(), 4),
    }

    if use_llm and not limit:
        from .compile_wiki import _save_index_cost

        if not usage.calls:
            previous = _load_index_costs().get("graph", {})

            stats.update({
                key: previous[key]
                for key in (
                    "calls",
                    "input_tokens",
                    "output_tokens",
                    "llm_seconds",
                    "cost_usd",
                )
                if key in previous
            })

        _save_index_cost("graph", stats)

    if limit:
        print(
            f"  WARNING: out/graph.json now holds only {len(pages)} pages "
            "(smoke test, cost not recorded). "
            "Run `python -m kb.graph_build` without --limit "
            "before graph_rag or the benchmark."
        )

    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"

    return json.loads(path.read_text()) if path.exists() else {}


# Keep edge source attributes separate from node-link endpoints.
_ENDPOINTS = {
    "source": "from",
    "target": "to",
}


def save(g: nx.MultiDiGraph) -> None:
    """Save graph as node-link JSON and GraphML."""

    config.OUT.mkdir(parents=True, exist_ok=True)

    data = nx.node_link_data(
        g,
        edges="edges",
        **_ENDPOINTS,
    )

    (config.OUT / "graph.json").write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8",
    )

    flat = nx.MultiDiGraph()

    for node, data in g.nodes(data=True):
        flat.add_node(
            node,
            **{key: str(value) for key, value in data.items()},
        )

    for source, target, data in g.edges(data=True):
        flat.add_edge(
            source,
            target,
            **{key: str(value) for key, value in data.items()},
        )

    nx.write_graphml(
        flat,
        config.OUT / "graph.graphml",
    )


def load() -> nx.MultiDiGraph:
    """Load graph from node-link JSON."""

    path = config.OUT / "graph.json"

    if not path.exists():
        raise SystemExit(
            "out/graph.json missing: run `python -m kb.graph_build` first"
        )

    data = json.loads(path.read_text(encoding="utf-8"))

    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit(
            "out/graph.json uses the old format, which lost each edge's "
            "source page: rerun `python -m kb.graph_build` "
            "(extracted triples are cached, so no new LLM calls)"
        )

    return nx.node_link_graph(
        data,
        directed=True,
        multigraph=True,
        edges="edges",
        **_ENDPOINTS,
    )


# --------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="deterministic + derived layers only",
    )

    parser.add_argument("--limit", type=int)

    parser.add_argument(
        "--similar",
        action="store_true",
        help="stretch: add SIMILAR_TO edges",
    )

    args = parser.parse_args()

    _, stats = build(
        use_llm=not args.no_llm,
        limit=args.limit,
        similar=args.similar,
    )

    print(json.dumps(stats, indent=2))
