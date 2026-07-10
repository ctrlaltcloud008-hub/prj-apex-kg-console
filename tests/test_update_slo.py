"""Behavior tests for the UPDATE_SLO proposal type reusing the workflow."""

import json

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.chat import ModelTurn, ToolCall
from apex_kg_console.models import ProposalDraft
from apex_kg_console.proposals import (
    MemoryProposalGateway,
    diff_proposed_change,
)

ALL_ROLES = ["viewers", "proposers", "reviewers"]
VALID_SLO = {
    "stage": "TRANSCODE",
    "processing_time_seconds": 12.5,
    "error_rate": 0.01,
    "backlog_items": 100,
    "throughput_per_second": 40.0,
}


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
        "/v1/threads", headers=headers, json={"title": "transcode"}
    ).json()["id"]
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "What is the transcode SLO?"},
    )
    message_id = next(
        m["id"]
        for m in client.get(
            f"/v1/threads/{thread_id}/messages", headers=headers
        ).json()
        if m["role"] == "assistant"
    )
    return thread_id, message_id


def _slo_submission(
    thread_id: str, message_id: str, change: dict[str, object] | None = None
) -> dict[str, object]:
    return {
        "type": "UPDATE_SLO",
        "service_name": "transcoder",
        "proposed_change": change if change is not None else dict(VALID_SLO),
        "rationale": "Error-rate target is stricter than the pipeline meets.",
        "evidence_references": [{"kind": "TICKET", "value": "SLO-42"}],
        "source_thread_id": thread_id,
        "source_message_id": message_id,
    }


def test_grounded_answer_may_carry_a_validated_update_slo_draft() -> None:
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
                            arguments={"service_name": "transcoder"},
                        )
                    ]
                )
            return ModelTurn(
                answer="Transcode error-rate SLO should tighten.",
                evidence_ids=[evidence[0].id],
                proposal=ProposalDraft(
                    type="UPDATE_SLO",
                    service_name="transcoder",
                    proposed_change=dict(VALID_SLO),
                    evidence_ids=[evidence[0].id],
                ),
            )

    class Tools:
        def call(self, name, arguments):
            del name, arguments
            return {"freshness": "g7", "facts": ["transcode error_rate 0.03"]}

    client = TestClient(
        create_test_app(model=Model(), tools=Tools(), groups=ALL_ROLES)
    )
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "slo"}
    ).json()["id"]

    response = client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "Tighten the transcode SLO."},
    )

    draft = next(
        d for name, d in _events(response.text) if name == "proposal.draft"
    )
    assert draft["type"] == "UPDATE_SLO"
    assert draft["proposed_change"]["stage"] == "TRANSCODE"


def test_update_slo_submission_and_application_reuse_the_workflow() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)

    created = client.post(
        "/v1/proposals",
        headers=headers,
        json=_slo_submission(thread_id, message_id),
    )
    assert created.status_code == 201
    proposal_id = created.json()["proposal_id"]
    assert created.json()["status"] == "PENDING"

    applied = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )
    assert applied.json()["status"] == "APPLIED"


def test_update_slo_rejects_invalid_change_and_missing_requirements() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)

    def submit(body: dict[str, object]) -> int:
        return client.post(
            "/v1/proposals", headers=headers, json=body
        ).status_code

    missing_field = dict(VALID_SLO)
    del missing_field["throughput_per_second"]
    assert submit(_slo_submission(thread_id, message_id, missing_field)) == 422

    extra_field = {**VALID_SLO, "availability": 0.99}
    assert submit(_slo_submission(thread_id, message_id, extra_field)) == 422

    out_of_bounds = {**VALID_SLO, "error_rate": 1.5}
    assert submit(_slo_submission(thread_id, message_id, out_of_bounds)) == 422

    unsupported_stage = {**VALID_SLO, "stage": "ARCHIVE"}
    assert (
        submit(_slo_submission(thread_id, message_id, unsupported_stage)) == 422
    )

    no_rationale = _slo_submission(thread_id, message_id)
    no_rationale["rationale"] = "   "
    assert client.post(
        "/v1/proposals", headers=headers, json=no_rationale
    ).status_code == 422

    no_reference = _slo_submission(thread_id, message_id)
    no_reference["evidence_references"] = []
    assert client.post(
        "/v1/proposals", headers=headers, json=no_reference
    ).status_code == 422


def test_update_slo_reuses_reject_and_stale_behavior() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)
    bob = {"X-Test-Identity": "bob@example.com"}

    rejected_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_slo_submission(thread_id, message_id),
    ).json()["proposal_id"]
    rejected = client.post(
        f"/v1/proposals/{rejected_id}/review",
        headers=bob,
        json={"decision": "REJECT", "reason": "backlog target too loose"},
    )
    assert rejected.json()["status"] == "REJECTED"

    stale_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_slo_submission(thread_id, message_id),
    ).json()["proposal_id"]
    gateway.set_subgraph("transcoder", {"topology_version": 2})
    stale = client.post(
        f"/v1/proposals/{stale_id}/review",
        headers=bob,
        json={"decision": "APPROVE"},
    )
    assert stale.json()["status"] == "STALE"


def test_update_slo_before_after_diff_reports_changed_targets() -> None:
    changes = diff_proposed_change(
        {"stage": "TRANSCODE", "error_rate": 0.03, "backlog_items": 100},
        {"stage": "TRANSCODE", "error_rate": 0.01, "backlog_items": 100},
    )
    assert [(c.field, c.current, c.proposed) for c in changes] == [
        ("error_rate", 0.03, 0.01)
    ]
