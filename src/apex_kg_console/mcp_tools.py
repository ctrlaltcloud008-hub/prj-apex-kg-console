"""Typed service-graph MCP read boundary for the Console agent.

The Console never speaks to Neo4j directly. It calls the four approved
read-only tools exposed by ``prj-apex-service-graph-mcp`` over streamable
HTTP and adapts each result into the ``{freshness, facts}`` shape the
bounded chat loop expects.
"""

import asyncio
import json
from collections.abc import Mapping
from datetime import UTC, datetime

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

APPROVED_TOOLS = frozenset(
    {
        "get_service_subgraph",
        "find_dependency_path",
        "get_services_touching_topic",
        "get_shared_infrastructure",
        "get_architecture_overview",
        "get_landscape",
    }
)


class McpReadTools:
    """Invokes one approved service-graph MCP read tool per call.

    A fresh session is opened per call. That is more than adequate for the
    console's interactive, low-volume traffic and keeps this adapter free of
    long-lived connection state.
    """

    def __init__(self, endpoint: str) -> None:
        self._endpoint = endpoint

    def call(
        self, name: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        """Runs one approved MCP read tool and returns typed evidence."""
        if name not in APPROVED_TOOLS:
            raise ValueError(f"tool '{name}' is not an approved read tool")
        text = asyncio.run(self._call_async(name, dict(arguments)))
        collected = datetime.now(UTC).isoformat()
        return {
            "freshness": f"live Neo4j via service-graph MCP @ {collected}",
            "facts": _facts_from_result(name, arguments, text),
        }

    async def _call_async(self, name: str, arguments: dict[str, object]) -> str:
        async with streamablehttp_client(self._endpoint) as (
            read,
            write,
            _get_session_id,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)
        return _extract_text(result)


def _extract_text(result: object) -> str:
    """Concatenates the text blocks of an MCP CallToolResult."""
    blocks = getattr(result, "content", None) or []
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts).strip()


def _facts_from_result(
    name: str, arguments: Mapping[str, object], text: str
) -> list[str]:
    """Renders the raw MCP JSON payload into grounded fact lines."""
    if not text:
        return [f"{name}({dict(arguments)}) returned no data."]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    # A ServiceNotFound / error body is a single object with a code.
    if isinstance(payload, dict) and payload.get("code"):
        return [f"{name}: {payload.get('message', text)}"]
    # Pretty JSON is grounded, verifiable evidence the model can cite.
    return [json.dumps(payload, indent=2, default=str)]
