"""Behavior tests for the ADD_STATE_TRANSITION proposal type."""

import json

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.chat import ModelTurn, ToolCall
from apex_kg_console.models import ProposalDraft
from apex_kg_console.proposals import MemoryProposalGateway

ALL_ROLES = ["viewers", "proposers", "reviewers"]
VALID_TRANSITION = {"from_state": "PROCESSING", "to_state": "PACKAGED"}


def _events(text: str) -> list[tuple[str, dict[str, object]]]:
    events = []
    name = ""
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            events.append((name, json.loads(line.removeprefix("data: "))))
    return events


def _source(client: TestClient, headers: dict[str, str]) -> tuple[str, str]:
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "packager"}
    ).json()["id"]
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "What transitions does the packager have?"},
    )
    message_id = next(
        m["id"]
        for m in client.get(
            f"/v1/threads/{thread_id}/messages", headers=headers
        ).json()
        if m["role"] == "assistant"
    )
    return thread_id, message_id


def _submission(
    thread_id: str, message_id: str, change: dict[str, object] | None = None
) -> dict[str, object]:
    return {
        "type": "ADD_STATE_TRANSITION",
        "service_name": "packager",
        "proposed_change": change if change is not None
        else dict(VALID_TRANSITION),
        "rationale": "Packager can move from processing to packaged.",
        "evidence_references": [{"kind": "OTHER", "value": "runbook#states"}],
        "source_thread_id": thread_id,
        "source_message_id": message_id,
    }


def test_grounded_answer_may_carry_a_state_transition_draft() -> None:
    class Model:
        def __init__(self) -> None:
            self.calls = 0

        def respond(self, question, evidence, allowed_tools):
            del question, allowed_tools
            self.calls += 1
            if self.calls == 1:
                return ModelTurn(
                    tool_calls=[
                        ToolCall(
                            name="get_service_subgraph",
                            arguments={"service_name": "packager"},
                        )
                    ]
                )
            return ModelTurn(
                answer="Packager is missing a processing to packaged edge.",
                evidence_ids=[evidence[0].id],
                proposal=ProposalDraft(
                    type="ADD_STATE_TRANSITION",
                    service_name="packager",
                    proposed_change=dict(VALID_TRANSITION),
                    evidence_ids=[evidence[0].id],
                ),
            )

    class Tools:
        def call(self, name, arguments):
            del name, arguments
            return {"freshness": "g9", "facts": ["packager states: PROCESSING"]}

    client = TestClient(
        create_test_app(model=Model(), tools=Tools(), groups=ALL_ROLES)
    )
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "states"}
    ).json()["id"]

    response = client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "Add the missing transition."},
    )

    draft = next(
        d for name, d in _events(response.text) if name == "proposal.draft"
    )
    assert draft["type"] == "ADD_STATE_TRANSITION"
    assert draft["proposed_change"] == VALID_TRANSITION


def test_state_transition_submission_and_application() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)

    proposal_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    ).json()["proposal_id"]
    applied = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )
    assert applied.json()["status"] == "APPLIED"


def test_identical_and_invalid_states_are_rejected() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)

    def submit(body: dict[str, object]) -> int:
        return client.post(
            "/v1/proposals", headers=headers, json=body
        ).status_code

    identical = {"from_state": "PROCESSING", "to_state": "PROCESSING"}
    assert submit(_submission(thread_id, message_id, identical)) == 422

    invalid_state = {"from_state": "PROCESSING", "to_state": "ARCHIVED"}
    assert submit(_submission(thread_id, message_id, invalid_state)) == 422

    extra_field = {**VALID_TRANSITION, "guard": "size>0"}
    assert submit(_submission(thread_id, message_id, extra_field)) == 422

    no_rationale = _submission(thread_id, message_id)
    no_rationale["rationale"] = "  "
    assert client.post(
        "/v1/proposals", headers=headers, json=no_rationale
    ).status_code == 422

    no_reference = _submission(thread_id, message_id)
    no_reference["evidence_references"] = []
    assert client.post(
        "/v1/proposals", headers=headers, json=no_reference
    ).status_code == 422


def test_state_transition_reuses_reject_and_stale_behavior() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)
    bob = {"X-Test-Identity": "bob@example.com"}

    rejected_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    ).json()["proposal_id"]
    rejected = client.post(
        f"/v1/proposals/{rejected_id}/review",
        headers=bob,
        json={"decision": "REJECT", "reason": "transition is invalid"},
    )
    assert rejected.json()["status"] == "REJECTED"

    stale_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    ).json()["proposal_id"]
    gateway.set_subgraph("packager", {"topology_version": 2})
    stale = client.post(
        f"/v1/proposals/{stale_id}/review",
        headers=bob,
        json={"decision": "APPROVE"},
    )
    assert stale.json()["status"] == "STALE"
