"""Behavior tests for ADD_ALERT proposal submission."""

import json

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.chat import ModelTurn, ToolCall
from apex_kg_console.models import ProposalDraft
from apex_kg_console.proposals import MemoryEventPublisher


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


def _source_message(
    client: TestClient, headers: dict[str, str]
) -> tuple[str, str]:
    """Creates a thread with one assistant message and returns their ids."""
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "Checkout"}
    ).json()["id"]
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "Does checkout alert on errors?"},
    )
    messages = client.get(
        f"/v1/threads/{thread_id}/messages", headers=headers
    ).json()
    message_id = next(m["id"] for m in messages if m["role"] == "assistant")
    return thread_id, message_id


def _submission(thread_id: str, message_id: str) -> dict[str, object]:
    return {
        "type": "ADD_ALERT",
        "service_name": "checkout",
        "proposed_change": {
            "alert_name": "CheckoutErrorRateHigh",
            "condition": "error_rate > 0.05 for 5m",
        },
        "rationale": "Checkout has no error-rate alert despite paging history.",
        "evidence_references": [
            {"kind": "INCIDENT", "value": "INC-4821", "label": "Outage"}
        ],
        "source_thread_id": thread_id,
        "source_message_id": message_id,
    }


def test_authorized_proposer_submits_pending_add_alert_proposal() -> None:
    client = TestClient(create_test_app(groups=["viewers", "proposers"]))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)

    created = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    )

    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "PENDING"
    assert body["proposed_by"] == "alice@example.com"
    assert body["type"] == "ADD_ALERT"
    assert body["service_name"] == "checkout"
    assert body["proposed_change"] == {
        "alert_name": "CheckoutErrorRateHigh",
        "condition": "error_rate > 0.05 for 5m",
    }
    assert body["baseline_fingerprint"]
    assert body["proposal_id"]

    fetched = client.get(
        f"/v1/proposals/{body['proposal_id']}", headers=headers
    )
    assert fetched.status_code == 200
    assert fetched.json() == body


def test_client_supplied_proposer_identity_is_rejected() -> None:
    client = TestClient(create_test_app(groups=["viewers", "proposers"]))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)
    body = _submission(thread_id, message_id)
    body["proposed_by"] = "attacker@example.com"

    response = client.post("/v1/proposals", headers=headers, json=body)

    assert response.status_code == 422


def test_viewer_without_proposer_role_cannot_submit() -> None:
    client = TestClient(create_test_app(groups=["viewers"]))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)

    response = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    )

    assert response.status_code == 403


def test_submission_requires_rationale_and_at_least_one_reference() -> None:
    client = TestClient(create_test_app(groups=["viewers", "proposers"]))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)

    blank_rationale = _submission(thread_id, message_id)
    blank_rationale["rationale"] = "   "
    assert (
        client.post(
            "/v1/proposals", headers=headers, json=blank_rationale
        ).status_code
        == 422
    )

    no_references = _submission(thread_id, message_id)
    no_references["evidence_references"] = []
    assert (
        client.post(
            "/v1/proposals", headers=headers, json=no_references
        ).status_code
        == 422
    )


def test_all_reference_kinds_are_retained_for_audit() -> None:
    client = TestClient(create_test_app(groups=["viewers", "proposers"]))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)
    body = _submission(thread_id, message_id)
    body["evidence_references"] = [
        {"kind": "INCIDENT", "value": "INC-1"},
        {"kind": "TICKET", "value": "JIRA-2", "label": "Root ticket"},
        {"kind": "REPOSITORY", "value": "prj-apex/checkout"},
        {"kind": "COMMIT", "value": "abc123"},
        {"kind": "OTHER", "value": "https://wiki/checkout"},
    ]

    created = client.post("/v1/proposals", headers=headers, json=body)

    assert created.status_code == 201
    stored = created.json()["evidence_references"]
    assert [r["kind"] for r in stored] == [
        "INCIDENT",
        "TICKET",
        "REPOSITORY",
        "COMMIT",
        "OTHER",
    ]
    assert stored[1]["label"] == "Root ticket"


def test_unsupported_type_and_extra_change_fields_are_rejected() -> None:
    client = TestClient(create_test_app(groups=["viewers", "proposers"]))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)

    unsupported = _submission(thread_id, message_id)
    unsupported["type"] = "TOPIC_CORRECTION"
    assert (
        client.post(
            "/v1/proposals", headers=headers, json=unsupported
        ).status_code
        == 422
    )

    extra_field = _submission(thread_id, message_id)
    extra_field["proposed_change"] = {
        "alert_name": "CheckoutErrorRateHigh",
        "condition": "error_rate > 0.05 for 5m",
        "severity": "page",
    }
    assert (
        client.post(
            "/v1/proposals", headers=headers, json=extra_field
        ).status_code
        == 422
    )


def test_proposal_source_must_belong_to_the_proposer() -> None:
    client = TestClient(create_test_app(groups=["viewers", "proposers"]))
    alice = {"X-Test-Identity": "alice@example.com"}
    bob = {"X-Test-Identity": "bob@example.com"}
    thread_id, message_id = _source_message(client, alice)

    foreign_thread = client.post(
        "/v1/proposals", headers=bob, json=_submission(thread_id, message_id)
    )
    assert foreign_thread.status_code == 404

    foreign_message = client.post(
        "/v1/proposals",
        headers=alice,
        json=_submission(thread_id, "does-not-exist"),
    )
    assert foreign_message.status_code == 404


def test_mcp_failure_creates_no_pending_proposal_and_preserves_draft() -> None:
    class FailingGateway:
        def submit(self, submission):
            del submission
            raise RuntimeError("service-graph MCP unavailable")

        def get(self, proposal_id):
            del proposal_id
            return None

    client = TestClient(
        create_test_app(
            groups=["viewers", "proposers"], gateway=FailingGateway()
        )
    )
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)

    response = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    )

    assert response.status_code == 503
    messages = client.get(
        f"/v1/threads/{thread_id}/messages", headers=headers
    ).json()
    assert any(m["id"] == message_id for m in messages)


def test_successful_submission_emits_idempotent_submitted_event() -> None:
    publisher = MemoryEventPublisher()
    client = TestClient(
        create_test_app(groups=["viewers", "proposers"], publisher=publisher)
    )
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)

    created = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    ).json()

    assert len(publisher.events) == 1
    event_type, payload = publisher.events[0]
    assert event_type == "KG_PROPOSAL_SUBMITTED"
    assert payload["proposal_id"] == created["proposal_id"]
    assert payload["proposed_by"] == "alice@example.com"


def test_event_publication_failure_does_not_fail_submission() -> None:
    class FailingPublisher:
        def publish(self, event_type, payload):
            del event_type, payload
            raise RuntimeError("Pub/Sub unavailable")

    client = TestClient(
        create_test_app(
            groups=["viewers", "proposers"], publisher=FailingPublisher()
        )
    )
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source_message(client, headers)

    response = client.post(
        "/v1/proposals",
        headers=headers,
        json=_submission(thread_id, message_id),
    )

    assert response.status_code == 201
    assert response.json()["status"] == "PENDING"


def test_grounded_answer_may_carry_a_validated_add_alert_draft() -> None:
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
                            arguments={"service_name": "checkout"},
                        )
                    ]
                )
            return ModelTurn(
                answer="Checkout has no error-rate alert.",
                evidence_ids=[evidence[0].id],
                proposal=ProposalDraft(
                    type="ADD_ALERT",
                    service_name="checkout",
                    proposed_change={
                        "alert_name": "CheckoutErrorRateHigh",
                        "condition": "error_rate > 0.05 for 5m",
                    },
                    evidence_ids=[evidence[0].id],
                ),
            )

    class Tools:
        def call(self, name, arguments):
            del name, arguments
            return {"freshness": "g42", "facts": ["checkout has no alert"]}

    client = TestClient(
        create_test_app(
            model=Model(), tools=Tools(), groups=["viewers", "proposers"]
        )
    )
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "Checkout"}
    ).json()["id"]

    response = client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "Does checkout alert on errors?"},
    )

    events = _events(response.text)
    names = [name for name, _ in events]
    assert "proposal.draft" in names
    draft = next(data for name, data in events if name == "proposal.draft")
    assert draft["type"] == "ADD_ALERT"
    assert draft["proposed_change"]["alert_name"] == "CheckoutErrorRateHigh"
    # The draft is conversational state only: it carries no durable proposal
    # identity, baseline, or lifecycle status.
    completed = events[-1][1]["proposal_draft"]
    assert "proposal_id" not in completed
    assert "status" not in completed
    assert "baseline_fingerprint" not in completed


def test_invalid_model_draft_is_rejected_within_budget() -> None:
    class Model:
        def __init__(self) -> None:
            self.calls = 0

        def respond(self, question, evidence, allowed_tools):
            del question, evidence, allowed_tools
            self.calls += 1
            return {
                "answer": "Add a severity to checkout.",
                "proposal": {
                    "type": "ADD_ALERT",
                    "service_name": "checkout",
                    "proposed_change": {
                        "alert_name": "A",
                        "condition": "c",
                        "severity": "page",
                    },
                    "evidence_ids": [],
                },
            }

    client = TestClient(
        create_test_app(model=Model(), groups=["viewers", "proposers"])
    )
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "Bad draft"}
    ).json()["id"]

    response = client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "Draft something invalid."},
    )

    events = _events(response.text)
    assert events[-1][0] == "response.error"
    assert events[-1][1]["code"] == "invalid_model_output"
