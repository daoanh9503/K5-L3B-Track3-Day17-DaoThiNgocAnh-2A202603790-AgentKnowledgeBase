"""Part 3 — Agentic retrieval with a sufficient context check.

Flat RAG retrieves once and hopes. Here a cheap controller model looks at the evidence
gathered so far and decides:

    sufficient?  -> answer
    otherwise    -> one more action: search(new query) | open_page(slug) | follow_links(slug)

until the evidence is sufficient or the step budget runs out.

python -m kb.agentic_rag "Can I use the 3D view together with map mode?"
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever


MAX_EVIDENCE_CHARS = 14000
PAGE_CHARS = 5000

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


# --------------------------------------------------------------------------- helpers

@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    """Load all crawled documentation pages, indexed by slug."""
    return {p["slug"]: p for p in load_pages()}


def _parse_json_response(response) -> dict:
    """Parse JSON returned by the LLM, including fenced JSON responses."""

    # Some LLM wrappers return an object with a .text attribute.
    if not isinstance(response, str):
        response = getattr(response, "text", str(response))

    response = response.strip()

    # Remove Markdown code fences if the model includes them.
    response = re.sub(r"^```(?:json)?\s*", "", response, flags=re.IGNORECASE)
    response = re.sub(r"\s*```$", "", response)

    # Extract the JSON object if there is extra text around it.
    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The LLM response does not contain a JSON object.")

    return json.loads(response[start:end + 1])


# --------------------------------------------------------------------------- tools

def tool_search(query: str, k: int = 4) -> list[dict]:
    """Search documentation chunks."""
    if not query.strip():
        return []

    return [
        {
            "id": c["id"],
            "slug": c["slug"],
            "text": c["text"],
        }
        for c in get_retriever().search(query, k)
    ]


def tool_open_page(slug: str) -> list[dict]:
    """Open a documentation page and return its content."""
    page = _pages().get(slug.strip().strip("[]"))

    if not page:
        return []

    return [
        {
            "id": f"{page['slug']}#page",
            "slug": page["slug"],
            "text": (
                f"{page['title']} (full page)\n\n"
                f"{page['markdown'][:PAGE_CHARS]}"
            ),
        }
    ]


def tool_follow_links(slug: str) -> list[dict]:
    """List pages linked from a documentation page."""
    page = _pages().get(slug.strip().strip("[]"))

    if not page:
        return []

    pages = _pages()
    lines = [
        f"- {s}: {pages[s]['title']}"
        for s in page.get("links", [])
        if s in pages
    ]

    next_page = page.get("next")
    if next_page in pages:
        lines.append(
            f"- {next_page}: {pages[next_page]['title']} (next page)"
        )

    return [
        {
            "id": f"{page['slug']}#links",
            "slug": page["slug"],
            "text": (
                f"Pages linked from {page['slug']}:\n"
                + ("\n".join(lines) if lines else "(No linked pages found.)")
            ),
        }
    ]


TOOLS = {
    "search": tool_search,
    "open_page": tool_open_page,
    "follow_links": tool_follow_links,
}


def _context(evidence: dict[str, dict]) -> str:
    """Format evidence and limit its size."""
    text = format_chunks(list(evidence.values()))

    if len(text) > MAX_EVIDENCE_CHARS:
        return text[-MAX_EVIDENCE_CHARS:]

    return text


# --------------------------------------------------------------------------- agent

def judge(
    question: str,
    evidence: dict[str, dict],
    history: list[dict],
) -> dict:
    """Ask the fast model whether the evidence is sufficient and what to do next.

    Always returns:
        {
            "sufficient": bool,
            "missing": str,
            "action": str,
            "arg": str
        }
    """

    context = _context(evidence)

    prompt = f"""
Question:
{question}

Evidence gathered so far:
{context if context else "(No evidence gathered yet.)"}

Previous actions and decisions:
{json.dumps(history, ensure_ascii=False, indent=2) if history else "(No previous actions.)"}

Based ONLY on the evidence above, decide whether it is sufficient to answer every
part of the question.

If it is not sufficient, choose exactly one useful next action:
- search: provide a new, specific search query.
- open_page: provide the slug of a relevant page already present in the evidence.
- follow_links: provide the slug of a relevant page already present in the evidence.

Do not repeat a previous action with the same argument.

Return only the required JSON object.
"""

    # Call the controller model: llm.chat(prompt, system=..., tier=...) -> str
    response = llm.chat(prompt, system=JUDGE_SYSTEM, tier="fast")

    try:
        result = _parse_json_response(response)
    except (ValueError, json.JSONDecodeError, TypeError):
        # Fail safely: do not claim that the evidence is sufficient.
        return {
            "sufficient": False,
            "missing": "The controller returned an invalid response.",
            "action": "answer",
            "arg": "",
        }

    # Normalize and validate the controller's response.
    sufficient = result.get("sufficient") is True
    missing = str(result.get("missing", "")).strip()
    action = str(result.get("action", "answer")).strip().lower()
    arg = str(result.get("arg", "")).strip()

    allowed_actions = {"answer", "search", "open_page", "follow_links"}

    if action not in allowed_actions:
        action = "answer"

    # If the controller says the evidence is sufficient, it must answer.
    if sufficient:
        action = "answer"
        missing = ""

    # An action requiring an argument cannot run without one.
    if action in {"search", "open_page", "follow_links"} and not arg:
        action = "answer"

    return {
        "sufficient": sufficient,
        "missing": missing,
        "action": action,
        "arg": arg,
    }


def answer(question: str, max_steps: int = 4) -> dict:
    """Run the agentic retrieval loop.

    1. Start with tool_search(question).
    2. Ask the controller whether the evidence is sufficient.
    3. If insufficient, execute one retrieval action.
    4. Add new evidence, deduplicating by ID.
    5. Stop when sufficient, stuck, or the step budget runs out.
    6. Generate the final answer from the collected context.

    Returns:
        {
            "answer": str,
            "pages": list[str],
            "steps": int,
            "sufficient": bool,
            "trace": list[dict],
            "context_tokens": int
        }
    """

    # Store evidence by ID so that duplicate chunks are not added.
    evidence: dict[str, dict] = {}

    # Record controller decisions and executed actions.
    trace: list[dict] = []

    # 1. Initial retrieval.
    initial_results = tool_search(question)

    for item in initial_results:
        evidence[item["id"]] = item

    sufficient = False

    # 2. Agentic retrieval loop.
    for step in range(max_steps):

        verdict = judge(
            question=question,
            evidence=evidence,
            history=trace,
        )

        # Stop if the evidence is sufficient.
        if verdict["sufficient"]:
            trace.append(verdict)
            sufficient = True
            break

        action = verdict["action"]
        arg = verdict["arg"]

        # If the controller requests an answer despite insufficient evidence,
        # stop rather than inventing another retrieval action.
        if action == "answer":
            trace.append(verdict)
            sufficient = False
            break

        # 3. Execute the selected retrieval action.
        tool = TOOLS.get(action)

        if tool is None:
            trace.append(verdict)
            break

        new_items = tool(arg)

        # 4. Deduplicate evidence by ID.
        added = 0

        for item in new_items:
            item_id = item["id"]

            if item_id not in evidence:
                evidence[item_id] = item
                added += 1

        # Record the decision and the number of new evidence items.
        trace.append({
            **verdict,
            "added": added,
        })

        # 5. Stop if the action did not add any new evidence.
        if added == 0:
            sufficient = False
            break

    # 6. Build context and generate the final answer.
    context = _context(evidence)

    generated = generate(question, context)

    # Support either a string result or a dictionary result.
    if isinstance(generated, dict):
        final_answer = generated.get("answer", "")
    else:
        final_answer = str(generated)

    # Collect unique page slugs in evidence order.
    pages = list(dict.fromkeys(
        item["slug"]
        for item in evidence.values()
        if item.get("slug")
    ))

    # Approximate token count (rough estimate: 1 token ≈ 4 characters).
    context_tokens = (len(context) + 3) // 4

    return {
        "answer": final_answer,
        "pages": pages,
        "steps": len(trace),
        "sufficient": sufficient,
        "trace": trace,
        "context_tokens": context_tokens,
    }


# --------------------------------------------------------------------------- CLI

if __name__ == "__main__":
    question = (
        " ".join(sys.argv[1:])
        or "Can I use the 3D view together with map mode?"
    )

    out = answer(question)

    for i, item in enumerate(out["trace"], 1):
        print(
            f"step {i}: sufficient={item['sufficient']} "
            f"-> {item['action']}({item['arg']}) "
            f"missing: {item['missing'][:80]}"
        )

    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))

    print(
        json.dumps(
            {
                key: out[key]
                for key in ("steps", "sufficient", "context_tokens")
            },
            ensure_ascii=False,
        )
    )