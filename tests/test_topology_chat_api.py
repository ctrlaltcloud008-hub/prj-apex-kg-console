"""Public HTTP/SSE behavior tests for grounded topology chat."""

import json

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.chat import ModelTurn, ToolCall


def _events(response_text: str) -> list[tuple[str, dict[str, object]]]:
    events = []
    event_name = ""
    for line in response_text.splitlines():
        if line.startswith("event: "):
            event_name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            events.append(
                (event_name, json.loads(line.removeprefix("data: ")))
            )
    return events


def test_grounded_answer_streams_current_tool_evidence_in_order() -> None:
    class Model:
        def __init__(self) -> None:
            self.calls = 0

        def respond(self, question, evidence, allowed_tools):
            self.calls += 1
            assert "query_graph" not in allowed_tools
            if self.calls == 1:
                return ModelTurn(
                    tool_calls=[
                        ToolCall(
                            name="get_service_subgraph",
                            arguments={"service_name": "checkout"},
                        )
                    ]
                )
            return ModelTurn(
                answer="Checkout depends on payments.",
                evidence_ids=[evidence[0].id],
            )

    class Tools:
        def call(self, name, arguments):
            assert name == "get_service_subgraph"
            assert arguments == {"service_name": "checkout"}
            return {
                "freshness": "graph-version-42",
                "facts": ["checkout DEPENDS_ON payments"],
            }

    client = TestClient(create_test_app(model=Model(), tools=Tools()))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread = client.post(
        "/v1/threads", headers=headers, json={"title": "Checkout"}
    ).json()

    response = client.post(
        f"/v1/threads/{thread['id']}/messages",
        headers=headers,
        json={"message": "What does checkout depend on?"},
    )

    assert response.status_code == 200
    events = _events(response.text)
    assert [name for name, _ in events] == [
        "response.started",
        "tool.started",
        "tool.completed",
        "evidence.available",
        "response.delta",
        "response.completed",
    ]
    evidence = events[3][1]
    assert evidence["tool"] == "get_service_subgraph"
    assert evidence["parameters"] == {"service_name": "checkout"}
    assert evidence["facts"] == ["checkout DEPENDS_ON payments"]
    assert evidence["freshness"] == "graph-version-42"
    assert evidence["state"] == "success"


def test_unsupported_question_returns_explicit_durable_limitation() -> None:
    client = TestClient(create_test_app())
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "Unsupported"}
    ).json()["id"]

    response = client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "What is the weather?"},
    )

    events = _events(response.text)
    completed = events[-1]
    assert completed[0] == "response.completed"
    assert completed[1]["limitation"] == (
        "No approved read tool can answer this question."
    )
    messages = client.get(
        f"/v1/threads/{thread_id}/messages", headers=headers
    ).json()
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[-1]["limitation"] is not None


def test_failed_tool_is_streamed_as_unavailable_not_as_graph_fact() -> None:
    class Model:
        def respond(self, question, evidence, allowed_tools):
            del question, allowed_tools
            if not evidence:
                return ModelTurn(
                    tool_calls=[
                        ToolCall(
                            name="find_dependency_path",
                            arguments={
                                "from_service": "checkout",
                                "to_service": "ledger",
                            },
                        )
                    ]
                )
            return ModelTurn(
                answer="The dependency path is unavailable.",
                limitation="The graph tool failed; no path can be claimed.",
            )

    class FailingTools:
        def call(self, name, arguments):
            del name, arguments
            raise RuntimeError("MCP unavailable")

    client = TestClient(create_test_app(model=Model(), tools=FailingTools()))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "Path"}
    ).json()["id"]

    response = client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "How does checkout reach ledger?"},
    )

    events = _events(response.text)
    evidence = next(
        data for name, data in events if name == "evidence.available"
    )
    assert evidence["state"] == "unavailable"
    assert evidence["facts"] == []
    assert evidence["error_code"] == "tool_unavailable"
    assert events[-1][0] == "response.completed"
    assert events[-1][1]["limitation"] is not None
