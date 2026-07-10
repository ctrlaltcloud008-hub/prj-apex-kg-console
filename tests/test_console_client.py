"""Contract tests for the Streamlit-to-Agent-API client."""

from datetime import UTC, datetime, timedelta

import httpx

from apex_kg_console.console_client import AgentApiClient


def test_console_client_performs_thread_workflow_only_through_http() -> None:
    now = datetime.now(UTC)
    state = {
        "id": "thread-1",
        "owner_email": "alice@example.com",
        "title": "Initial",
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
        "expires_at": (now + timedelta(days=90)).isoformat(),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.method == "PATCH":
            state["title"] = "Renamed"
        if request.method == "GET" and request.url.path == "/v1/threads":
            return httpx.Response(200, json=[state])
        status_code = 201 if request.method == "POST" else 200
        return httpx.Response(status_code, json=state)

    client = AgentApiClient(
        "https://agent-api.internal",
        transport=httpx.MockTransport(handler),
    )

    assert client.create_thread("Initial").title == "Initial"
    assert client.list_threads()[0].id == "thread-1"
    assert client.get_thread("thread-1").owner_email == "alice@example.com"
    assert client.rename_thread("thread-1", "Renamed").title == "Renamed"
    client.delete_thread("thread-1")
