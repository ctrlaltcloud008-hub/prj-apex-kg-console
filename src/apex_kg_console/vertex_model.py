"""Gemini-on-Vertex reasoning boundary for the bounded topology chat.

The design's default: Gemini on Vertex AI with low temperature and
JSON-constrained output. Authenticates via Application Default Credentials
(`gcloud auth application-default login`). Shares the prompt contract and
JSON parsing with the Anthropic adapter via `agent_prompt`, so both providers
return identical structured turns.
"""

import os
from collections.abc import Mapping

from google import genai
from google.genai import types

from apex_kg_console.agent_prompt import (
    SYSTEM,
    normalize_turn,
    parse_json_object,
    render_prompt,
)

_MODEL = "gemini-2.5-flash"


class VertexModel:
    """Gemini (Vertex AI) implementation of the chat model boundary."""

    def __init__(
        self,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
    ) -> None:
        project = project or os.environ.get("VERTEX_PROJECT")
        location = location or os.environ.get("VERTEX_LOCATION", "us-central1")
        if not project:
            raise ValueError(
                "VERTEX_PROJECT (GCP project id) must be set for the Vertex "
                "model; run `gcloud auth application-default login` too"
            )
        self._client = genai.Client(
            vertexai=True, project=project, location=location
        )
        self._model = model or os.environ.get("VERTEX_MODEL", _MODEL)

    def respond(
        self,
        question: str,
        evidence: list,
        allowed_tools: frozenset[str],
    ) -> Mapping[str, object]:
        """Returns the next schema-shaped turn as a plain dict."""
        del allowed_tools
        response = self._client.models.generate_content(
            model=self._model,
            contents=render_prompt(question, evidence),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return normalize_turn(parse_json_object(response.text or ""))
