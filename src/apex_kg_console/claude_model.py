"""Anthropic Claude reasoning boundary for the bounded topology chat.

Called once per turn: given the question and evidence gathered so far, it
returns the next structured turn (typed read-tool calls, or a grounded final
answer). Read-only tools only; proposal drafting is policy-gated downstream.
The prompt contract and JSON parsing are shared with the Vertex adapter via
`agent_prompt`, so both providers behave identically.
"""

from collections.abc import Mapping

import anthropic

from apex_kg_console.agent_prompt import (
    SYSTEM,
    normalize_turn,
    parse_json_object,
    render_prompt,
)

_MODEL = "claude-opus-4-8"


class ClaudeModel:
    """Claude implementation of the chat model boundary."""

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = _MODEL,
    ) -> None:
        self._client = client or anthropic.Anthropic()
        self._model = model

    def respond(
        self,
        question: str,
        evidence: list,
        allowed_tools: frozenset[str],
    ) -> Mapping[str, object]:
        """Returns the next schema-shaped turn as a plain dict."""
        del allowed_tools
        message = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=SYSTEM,
            messages=[
                {"role": "user", "content": render_prompt(question, evidence)}
            ],
        )
        text = "".join(
            block.text for block in message.content if block.type == "text"
        )
        return normalize_turn(parse_json_object(text))
