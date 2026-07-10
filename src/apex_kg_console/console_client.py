"""Typed Agent API client used by the Streamlit runtime."""

import json
from collections.abc import Iterator, Mapping

import httpx

from apex_kg_console.models import Thread


class AgentApiClient:
    """Exposes thread operations without any graph or database access."""

    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url,
            headers=headers,
            transport=transport,
            timeout=10.0,
        )

    def create_thread(self, title: str) -> Thread:
        response = self._client.post("/v1/threads", json={"title": title})
        response.raise_for_status()
        return Thread.model_validate(response.json())

    def list_threads(self) -> list[Thread]:
        response = self._client.get("/v1/threads")
        response.raise_for_status()
        return [Thread.model_validate(item) for item in response.json()]

    def get_thread(self, thread_id: str) -> Thread:
        response = self._client.get(f"/v1/threads/{thread_id}")
        response.raise_for_status()
        return Thread.model_validate(response.json())

    def rename_thread(self, thread_id: str, title: str) -> Thread:
        response = self._client.patch(
            f"/v1/threads/{thread_id}", json={"title": title}
        )
        response.raise_for_status()
        return Thread.model_validate(response.json())

    def delete_thread(self, thread_id: str) -> None:
        response = self._client.delete(f"/v1/threads/{thread_id}")
        response.raise_for_status()

    def list_messages(self, thread_id: str) -> list[dict[str, object]]:
        response = self._client.get(f"/v1/threads/{thread_id}/messages")
        response.raise_for_status()
        return response.json()

    def send_message(
        self, thread_id: str, message: str
    ) -> Iterator[tuple[str, dict[str, object]]]:
        """Streams (event, data) pairs from the agent's SSE response."""
        with self._client.stream(
            "POST",
            f"/v1/threads/{thread_id}/messages",
            json={"message": message},
            headers={"Accept": "text/event-stream"},
            timeout=120.0,
        ) as response:
            response.raise_for_status()
            event = "message"
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    payload = line[len("data:") :].strip()
                    yield event, json.loads(payload) if payload else {}
