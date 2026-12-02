"""Part 4 — Enrichment + compiled wiki ("LLM wiki", Karpathy 2026).

RAG re-discovers knowledge at every question. A compiled wiki does the reading ONCE:

  1. enrich   - per page: summary, topic tags (closed vocabulary), atomic facts      (fast model)
  2. dedup    - detect near-duplicate pages (Timeline JS vs Timeline React) by shingles (no LLM)
  3. compile  - per topic: one article from the member pages' facts PLUS related facts from
                other pages, with a "Conflicts" section when sources disagree        (strong model)
  4. lint     - collect every conflict into data/wiki/_lint.md; write data/wiki/index.md

    python -m kb.compile_wiki              # build data/wiki/ (~110 fast + ~25 strong calls)
    python -m kb.compile_wiki --ask "Does PDF export need a third-party library?"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache

from . import config, llm
from .chunking import heading_chunks
from .crawl import load_pages
from .flat_rag import generate
from .retriever import BM25, Retriever, tokenize

# Closed topic vocabulary: a fixed list keeps tagging consistent across 110 pages.
TOPICS = {
    "getting-started": "installing and importing Nexus, chart basics, architecture, first chart",
    "frameworks": "using Nexus with React, Angular, Vue, plain JavaScript; component references",
    "build-typescript": "Webpack, Rollup, TypeScript declarations, UMD and ESM bundles",
    "versions-upgrading": "upgrading, release cadence, deprecation process, alpha and beta features",
    "dependencies-security": "third-party libraries, runtime dependencies, security, obfuscation",
    "data-loading": "loading and merging data, serialize, data format, Neo4j",
    "layouts": "chart.layout, organic/sequential/radial layouts, arrangements",
    "combos": "combos, opening and closing combos, arrangements inside combos",
    "styling-fonts": "node, link and combo styling, fonts, font icons, right-to-left text",
    "events-interaction": "events, handlers, user interaction",
    "rendering-performance": "WebGL and canvas rendering, performance, resizing",
    "map-mode": "map mode, Leaflet, geographic positions",
    "3d-view": "3D view, camera, perspective",
    "export": "chart.export, PDF, PNG, JPEG and SVG export, image formats, CORS",
    "graph-analysis": "graph engine, centrality measures, neighbours, self links",
    "aggregate-links": "link aggregation, aggregate links API",
    "time": "time bar, time zones, handling time",
    "timeline-component": "Nexus Timeline essentials, entities, markers, heatmap, scales, time series, data, events",
    "timeline-migration": "migrating to Timeline 2.0, removed and replaced APIs",
    "accessibility": "accessibility, keyboard, screen readers",
    "troubleshooting": "troubleshooting, coding and testing tips, asynchronous JavaScript",
    "examples": "example applications and demos",
}

NOTES_SYSTEM = """You index one documentation page of the Graph Nexus JavaScript SDK.
Reply with one JSON object and nothing else:
{"summary": "<one sentence, at most 30 words>",
 "topics": ["<1 to 3 topic ids from the list>"],
 "facts": ["<atomic fact>", ...]}
Facts: at most 10, each one self-contained sentence that names its subject (write "PDF export needs no
dependency", not "It needs none"). Keep exact API names, option names, defaults, version numbers,
limitations and requirements. Copy claims faithfully even if they look wrong."""

COMPILE_SYSTEM = """You maintain a compiled wiki about the Graph Nexus JavaScript SDK.
Write one markdown article for the given topic, using ONLY the facts provided. Every bullet ends with
its source slug(s) in square brackets, e.g. [graph-nexus-features-pdf-export].
Structure:
# <Topic title>
<2-3 sentence overview>
## Key facts
- ...
## How to
- <short procedural notes, if the facts support any>
## Conflicts and caveats
- Compare facts from DIFFERENT pages. If two sources disagree (e.g. one says "no dependency", another
  says a library is required), write "CONFLICT: <claim A> [slug-a] vs <claim B> [slug-b]".
- Write "None found." if nothing disagrees.
## Related topics
- <topic ids>"""

NOTES_FILE = config.OUT / "page_notes.json"


# ------------------------------------------------------------------- 1. enrich
def _parse_json_response(response) -> dict:
    """Parse a JSON object returned by the LLM."""

    if not isinstance(response, str):
        response = getattr(response, "text", str(response))

    response = response.strip()

    # Remove Markdown code fences
    response = re.sub(
        r"^```(?:json)?\s*",
        "",
        response,
        flags=re.IGNORECASE,
    )
    response = re.sub(r"\s*```$", "", response)

    # Extract JSON object
    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("No valid JSON object found in LLM response.")

    return json.loads(response[start:end + 1])


def enrich(pages: list[dict]) -> dict[str, dict]:
    cached = json.loads(NOTES_FILE.read_text()) if NOTES_FILE.exists() else {}
    todo = [p for p in pages if p["slug"] not in cached]
    if todo:
        print(f"  enriching {len(todo)} pages with {config.WORKERS} workers ...")
        for page, notes in zip(todo, llm.pmap(page_notes, todo)):
            cached[page["slug"]] = notes
        NOTES_FILE.write_text(json.dumps(cached, indent=1, ensure_ascii=False))
    return {p["slug"]: cached[p["slug"]] for p in pages}


# -------------------------------------------------------------------- 2. dedup
def shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def page_notes(page: dict) -> dict:
    """Summary, topics and facts for one documentation page."""

    # Build the page information
    prompt = f"""
Index the following Graph Nexus SDK documentation page.

Page title:
{page["title"]}

Page slug:
{page["slug"]}

Page section:
{page.get("section", "unknown")}

Documentation markdown:
{page.get("markdown", "")[:6000]}

Allowed topic IDs:
{json.dumps(TOPICS, ensure_ascii=False, indent=2)}

Instructions:
1. Write a one-sentence summary with at most 30 words.
2. Select between 1 and 3 topic IDs from the allowed topic list.
3. Extract at most 10 atomic facts.
4. Every fact must be self-contained and explicitly name its subject.
5. Preserve exact API names, option names, defaults, version numbers,
   limitations and requirements.
6. Do not invent information that is not present in the documentation.

Return only the JSON object required by the system instructions.
"""

    # Call the fast model
    response = llm.chat(
        prompt,
        system=NOTES_SYSTEM,
        tier="fast",
    )

    # Parse model response
    try:
        result = _parse_json_response(response)
    except (ValueError, json.JSONDecodeError, TypeError):
        result = {}

    # Validate summary
    summary = str(result.get("summary", "")).strip()

    if not summary:
        summary = f"Documentation page about {page['title']}."

    # Validate topics against the closed vocabulary
    raw_topics = result.get("topics", [])

    if not isinstance(raw_topics, list):
        raw_topics = []

    topics = list(dict.fromkeys(
        str(topic).strip()
        for topic in raw_topics
        if isinstance(topic, str) and topic.strip() in TOPICS
    ))[:3]

    # Default topic if the model returns no valid topic
    if not topics:
        page_hint = (
            page.get("section", "") + " " + page.get("slug", "")
        ).lower()

        if "example" in page_hint or "demo" in page_hint:
            topics = ["examples"]
        else:
            topics = ["getting-started"]

    # Validate facts
    raw_facts = result.get("facts", [])

    if not isinstance(raw_facts, list):
        raw_facts = []

    facts = list(dict.fromkeys(
        str(fact).strip()
        for fact in raw_facts
        if isinstance(fact, str) and fact.strip()
    ))[:10]

    return {
        "summary": summary,
        "topics": topics,
        "facts": facts,
    }

# ------------------------------------------------------------------ 3. compile
_FENCE_RE = re.compile(r"^\s*```(?:markdown|md)?\s*\n(.*?)\n```\s*$", re.DOTALL)
_LINK_RE = re.compile(r"\[([a-z0-9][a-z0-9._-]*)\]")   # [slug] citations, as COMPILE_SYSTEM asks


def _canon(slug: str, alias: dict[str, str]) -> str:
    seen = set()
    while slug in alias and slug not in seen:  # theo chuỗi a->b->c, chống vòng lặp
        seen.add(slug)
        slug = alias[slug]
    return slug


def _dedupe(facts: list[tuple[str, str]], alias: dict[str, str]) -> list[tuple[str, str]]:
    out, seen = [], set()
    for slug, fact in facts:
        slug, fact = _canon(slug.strip(), alias), " ".join(fact.split())
        if not slug or not fact:
            continue
        key = (slug, fact.casefold())
        if key not in seen:
            seen.add(key)
            out.append((slug, fact))
    return sorted(out, key=lambda sf: sf[0])  # prompt ổn định -> output ổn định


def _fmt(facts: list[tuple[str, str]]) -> str:
    return "\n".join(f"- [{s}] {f}" for s, f in facts) or "(none)"


def compile_topic(topic: str, member_facts: list[tuple[str, str]], related_facts: list[tuple[str, str]],
                  duplicates: list[tuple[str, str]]) -> str:
    """Return the markdown article for one topic (strong tier, COMPILE_SYSTEM).

    member_facts / related_facts: [(slug, fact)]. Related facts come from pages NOT tagged with this
    topic; they are what lets the compiler notice cross-page conflicts. duplicates: [(dup, canonical)].
    """
    topic = topic.strip()
    alias = {d.strip(): c.strip() for d, c in duplicates
             if d.strip() and c.strip() and d.strip() != c.strip()}

    members = _dedupe(member_facts, alias)
    member_slugs = {s for s, _ in members}
    member_keys = {(s, f.casefold()) for s, f in members}
    related = [(s, f) for s, f in _dedupe(related_facts, alias)
               if s not in member_slugs and (s, f.casefold()) not in member_keys]

    if not members:
        return f"# {topic}\n\n_No facts available for this topic yet._\n"

    dup_lines = "\n".join(f"- [{d}] → [{_canon(c, alias)}]" for d, c in sorted(alias.items()))
    user = (
        f"# Topic\n{topic}\n\n"
        f"## Member facts (pages tagged with this topic — the article's content)\n{_fmt(members)}\n\n"
        f"## Related facts (pages NOT tagged with this topic — use only for context and to detect "
        f"conflicts with member facts; do not build the article around them)\n{_fmt(related)}\n\n"
        f"## Duplicate pages (always cite the canonical slug, never the duplicate)\n{dup_lines or '(none)'}\n\n"
        f"Write the article now. Start with `# {topic}`. Output markdown only."
    )

    text = (llm.chat(user, system=COMPILE_SYSTEM, tier="strong") or "").strip()

    m = _FENCE_RE.match(text)  # bỏ code fence nếu model bọc cả bài
    if m:
        text = m.group(1).strip()
    if alias:  # ép link về slug gốc dù model quên
        text = _LINK_RE.sub(lambda mm: f"[{_canon(mm.group(1), alias)}]", text)
    if not text.lstrip().startswith("# "):
        text = f"# {topic}\n\n{text}"
    return text.rstrip() + "\n"


def find_near_duplicates(
    pages: list[dict],
    threshold: float = 0.5,
) -> dict[str, str]:
    """Map each duplicate slug -> its canonical slug.

    Two pages are near-duplicates when the Jaccard similarity of their
    5-word shingles is >= threshold.

    Compare only pages from different sections.
    The lexicographically first slug is the canonical page.
    """

    # Sort pages by slug to make canonical selection deterministic
    sorted_pages = sorted(pages, key=lambda p: p["slug"])

    # Precompute shingles for every page
    page_shingles = {
        page["slug"]: shingles(page.get("markdown", ""))
        for page in sorted_pages
    }

    duplicates = {}

    # Compare pairs of pages
    for i, page_a in enumerate(sorted_pages):
        slug_a = page_a["slug"]
        section_a = page_a.get("section")

        shingles_a = page_shingles[slug_a]

        if not shingles_a:
            continue

        for page_b in sorted_pages[i + 1:]:
            slug_b = page_b["slug"]
            section_b = page_b.get("section")

            # Only compare pages from different sections
            if section_a == section_b:
                continue

            shingles_b = page_shingles[slug_b]

            if not shingles_b:
                continue

            # Jaccard similarity
            intersection = len(shingles_a & shingles_b)
            union = len(shingles_a | shingles_b)

            if union == 0:
                continue

            similarity = intersection / union

            if similarity >= threshold:
                # Always resolve to the earliest canonical slug
                canonical = duplicates.get(slug_a, slug_a)

                # Do not map a page to itself
                if slug_b != canonical:
                    duplicates[slug_b] = canonical

    return duplicates

def build(limit: int | None = None) -> dict:
    pages = load_pages()[:limit] if limit else load_pages()
    llm.reset_usage()
    notes = enrich(pages)
    dup = find_near_duplicates(pages)
    print(f"  {len(dup)} near-duplicate pages (e.g. {next(iter(dup.items()), None)})")

    # all facts, searchable, for cross-topic lookups
    all_facts = [(slug, f) for slug, n in notes.items() if slug not in dup for f in n["facts"]]
    fact_index = BM25([tokenize(f) for _, f in all_facts])

    by_topic: dict[str, list[str]] = defaultdict(list)
    for slug, n in notes.items():
        for t in n["topics"]:
            by_topic[t].append(slug)

    jobs = []
    for topic, slugs in sorted(by_topic.items()):
        members = [(s, f) for s in slugs if s not in dup for f in notes[s]["facts"]]
        query = tokenize(TOPICS[topic] + " " + " ".join(f for _, f in members)[:1500])
        related = [all_facts[i] for i, _ in fact_index.top(query, 40) if all_facts[i][0] not in slugs][:15]
        dups = [(d, c) for d, c in dup.items() if d in slugs or c in slugs]
        jobs.append((topic, members, related, dups))
    print(f"  compiling {len(jobs)} topic articles ...")
    articles = llm.pmap(lambda job: compile_topic(*job), jobs)

    for old in config.WIKI_DIR.glob("*.md"):
        old.unlink()
    lint = []
    for (topic, *_), text in zip(jobs, articles):
        (config.WIKI_DIR / f"{topic}.md").write_text(text + "\n", encoding="utf-8")
        lint += [f"- **{topic}**: {line.lstrip('- ').strip()}" for line in text.splitlines()
                 if "CONFLICT" in line.upper() and line.lstrip().startswith("-")]
    index = ["# Graph Nexus wiki — index", "", "## Topics", ""]
    index += [f"- [{t}]({t}.md) — {TOPICS[t]} ({len(by_topic[t])} pages)" for t in sorted(by_topic)]
    index += ["", "## Pages", ""]
    index += [f"- {s}: {n['summary']} (topics: {', '.join(n['topics'])})"
              + (f" — duplicate of {dup[s]}" if s in dup else "") for s, n in sorted(notes.items())]
    (config.WIKI_DIR / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    (config.WIKI_DIR / "_lint.md").write_text("# Lint: conflicts found while compiling\n\n"
                                              + ("\n".join(lint) or "None found.") + "\n", encoding="utf-8")
    u = llm.reset_usage()
    stats = {"pages": len(pages), "topics": len(jobs), "duplicates": len(dup), "conflict_lines": len(lint),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if limit:
        print(f"  WARNING: data/wiki now covers only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.compile_wiki` without --limit before the benchmark.")
    else:
        _save_index_cost("wiki", stats)
    return stats


def _save_index_cost(name: str, stats: dict) -> None:
    path = config.OUT / "index_costs.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = stats
    path.write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------- 4. ask
@lru_cache(maxsize=1)
def _wiki_retriever() -> Retriever:
    pages = []
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name.startswith("_") or path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        title = (re.search(r"^# (.+)$", text, re.M) or [None, path.stem])[1]
        pages.append({"slug": f"wiki:{path.stem}", "title": title, "section": "wiki", "markdown": text})
    if not pages:
        raise SystemExit("data/wiki is empty: run `python -m kb.compile_wiki` first")
    return Retriever([c for p in pages for c in heading_chunks(p)], use_embeddings=False)


def answer(question: str, k: int = 6) -> dict:
    chunks = _wiki_retriever().search(question, k)
    context = "\n\n".join(f"[{c['slug']}] {c['text']}" for c in chunks)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "wiki_pages": list(dict.fromkeys(c["slug"] for c in chunks)), "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N pages (smoke test)")
    ap.add_argument("--ask", help="answer a question from the compiled wiki")
    args = ap.parse_args()
    if args.ask:
        out = answer(args.ask)
        print(out["answer"], "\n\nwiki:", ", ".join(out["wiki_pages"]))
        sys.exit()
    print(json.dumps(build(args.limit), indent=2))
    print(f"Wrote {config.WIKI_DIR}/index.md, _lint.md and topic articles")
