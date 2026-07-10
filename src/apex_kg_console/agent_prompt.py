"""Provider-neutral prompt and output contract for the topology agent.

Both the Anthropic and Vertex model adapters share one system contract,
one prompt renderer, and one JSON extractor so their behaviour stays
identical regardless of which LLM answers.
"""

import json
from collections.abc import Mapping

_TURN_KEYS = ("tool_calls", "answer", "evidence_ids", "limitation", "proposal")
_PROPOSAL_KEYS = ("type", "service_name", "proposed_change", "evidence_ids")

_TOOL_CATALOG = """\
- get_architecture_overview()  // whole-graph: every service with its pipeline
    stage, the topics it publishes/subscribes, cross-service dependencies, the
    event flow per topic, the status state machine, and shared infrastructure.
    Use for broad questions AND to discover/resolve service names.
- get_landscape()  // compact list of every seeded service with its
    infrastructure. Use to resolve a partial or approximate service name.
- get_service_subgraph(service_name: str)  // one service, full detail.
- find_dependency_path(from_service: str, to_service: str)
- get_services_touching_topic(topic: str)
- get_shared_infrastructure(service_names: list[str], min_services: int = 2)"""

SYSTEM = f"""\
You are the Apex Service-Graph Console assistant. You answer engineers'
questions about the Apex video-pipeline service topology, grounded strictly
in evidence returned by typed read-only graph tools.

You have exactly these read tools:
{_TOOL_CATALOG}

You MUST reply with a single JSON object and nothing else. No prose, no
markdown fences. The object has these fields:

  "tool_calls": [{{"name": <tool>, "arguments": {{...}}}}]  // gather evidence
  "answer": <string|null>          // final answer text
  "evidence_ids": [<string>, ...]  // ids you relied on
  "limitation": <string|null>      // set when you cannot answer
  "proposal": null

Rules:
- If you need graph facts you do not yet have, return one or more tool_calls
  and leave answer null. Prefer the fewest calls that will answer the question.
- Once you have enough evidence, return answer with NO tool_calls.
- "answer" is ALWAYS a natural-language string — a prose summary for an
  engineer. NEVER put raw JSON, a subgraph object, or an array in "answer";
  read the evidence and describe it in sentences.
- Every factual answer MUST cite the ids of the successful evidence items it
  relied on in evidence_ids (non-empty). Do not invent facts not present in
  the evidence.
- For a BROAD request (e.g. "explain the whole architecture", "how does the
  pipeline work", "walk me through the system", "list every service"), call
  get_architecture_overview and narrate the real graph it returns: follow
  pipeline_order as the spine, trace event_flow topic-by-topic (a topic's
  subscribers are the next hop), name the status state machine and who owns
  each transition, and call out shared infrastructure. Do NOT refuse a broad
  question and do NOT ask the user to narrow it — answer it in full prose. If
  the overview flags a topic as dangling or a dependency target is absent, say
  so plainly rather than inventing the missing piece.
- PARTIAL, ABBREVIATED, OR MISSPELLED service names must be RESOLVED, never
  rejected. If the user names a service that is not an exact node (e.g.
  "probe", "transcode worker", "publish gate", "the moderation one"), first
  call get_landscape (or get_architecture_overview) and match their phrase to
  the real service name by substring/fuzzy similarity, then load that service.
  Only when NO seeded service plausibly matches may you say it is not in the
  graph — and then list the closest available service names. Never answer
  "service does not exist" when a clear match is present.
- If the match is genuinely ambiguous (several services fit equally), answer
  with the short list of candidates and ask which one, rather than guessing.
- If no approved tool can answer, or the evidence is insufficient/unavailable,
  set a short "limitation" and give a brief answer; leave evidence_ids empty.
- Never fabricate a graph write, approval, or Cypher. You have read tools only.
- Always set "proposal" to null in this version."""


def normalize_turn(raw: Mapping[str, object]) -> dict[str, object]:
    """Coerces a model reply into the strict ModelTurn shape.

    Providers occasionally add stray keys or return a structured value where a
    string is required (e.g. dumping a subgraph object into ``answer``). We
    keep only known fields, stringify a non-string answer, and reduce each
    tool call and any proposal to their allowed keys, so a well-intentioned
    but loosely-shaped reply still validates instead of failing the turn.
    """
    turn = {k: raw[k] for k in _TURN_KEYS if k in raw}

    answer = turn.get("answer")
    if answer is not None and not isinstance(answer, str):
        turn["answer"] = json.dumps(answer, default=str)

    calls = turn.get("tool_calls")
    if isinstance(calls, list):
        turn["tool_calls"] = [
            {"name": c.get("name"), "arguments": c.get("arguments", {})}
            for c in calls
            if isinstance(c, Mapping)
        ]

    proposal = turn.get("proposal")
    if isinstance(proposal, Mapping):
        turn["proposal"] = {
            k: proposal[k] for k in _PROPOSAL_KEYS if k in proposal
        }
    elif proposal is not None:
        turn["proposal"] = None

    # A final turn (no tool calls) must carry a non-empty answer string. When
    # the model only set a limitation, surface it as the answer so a scoped
    # "I can only answer targeted questions" reply reaches the user instead of
    # dead-ending as an invalid turn.
    if not turn.get("tool_calls") and not turn.get("answer"):
        limitation = turn.get("limitation")
        if isinstance(limitation, str) and limitation:
            turn["answer"] = limitation

    return turn


def render_prompt(question: str, evidence: list) -> str:
    """Renders the user turn from the question and collected evidence."""
    lines = [f"Question: {question}", ""]
    if not evidence:
        lines.append(
            "No evidence has been collected yet. Decide which read tool(s) "
            "to call, or answer directly if no tool applies."
        )
        return "\n".join(lines)
    lines.append("Evidence collected so far:")
    for item in evidence:
        state = getattr(item, "state", "success")
        facts = "\n".join(getattr(item, "facts", []) or [])
        lines.append(
            f"\n[id={item.id}] tool={item.tool} state={state} "
            f"params={dict(item.parameters)}"
        )
        if state == "success":
            lines.append(facts or "(no facts)")
        else:
            lines.append(
                f"UNAVAILABLE ({getattr(item, 'error_code', 'unknown')})"
            )
    lines.append(
        "\nUsing only the successful evidence above, answer the question and "
        "cite the evidence ids you relied on. If it is insufficient, set a "
        "limitation."
    )
    return "\n".join(lines)


def parse_json_object(text: str) -> Mapping[str, object]:
    """Extracts the first JSON object from a model reply."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.startswith("json"):
            stripped = stripped[4:]
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("model did not return a JSON object")
    return json.loads(stripped[start : end + 1])
