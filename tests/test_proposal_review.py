"""Behavior tests for ADD_ALERT proposal review and application."""

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.models import ReviewDecision
from apex_kg_console.proposals import (
    MemoryEventPublisher,
    MemoryProposalGateway,
    ProposalSubmission,
    SelfApprovalError,
)

ALL_ROLES = ["viewers", "proposers", "reviewers"]


def _submit(
    client: TestClient,
    proposer: str,
    *,
    service_name: str = "checkout",
) -> str:
    headers = {"X-Test-Identity": proposer}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": service_name}
    ).json()["id"]
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": f"Does {service_name} alert on errors?"},
    )
    message_id = next(
        m["id"]
        for m in client.get(
            f"/v1/threads/{thread_id}/messages", headers=headers
        ).json()
        if m["role"] == "assistant"
    )
    return client.post(
        "/v1/proposals",
        headers=headers,
        json={
            "type": "ADD_ALERT",
            "service_name": service_name,
            "proposed_change": {
                "alert_name": "ErrorRateHigh",
                "condition": "error_rate > 0.05",
            },
            "rationale": "Missing error-rate alert coverage.",
            "evidence_references": [{"kind": "INCIDENT", "value": "INC-1"}],
            "source_thread_id": thread_id,
            "source_message_id": message_id,
        },
    ).json()["proposal_id"]


def test_reviewer_approves_pending_proposal_and_mcp_applies_it() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    proposal_id = _submit(client, "alice@example.com")

    reviewed = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )

    assert reviewed.status_code == 200
    body = reviewed.json()
    assert body["status"] == "APPLIED"
    assert body["reviewed_by"] == "bob@example.com"
    assert body["applied_at"] is not None

    fetched = client.get(
        f"/v1/proposals/{proposal_id}",
        headers={"X-Test-Identity": "bob@example.com"},
    )
    assert fetched.json()["status"] == "APPLIED"


def test_self_approval_is_rejected_by_the_agent_api() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    proposal_id = _submit(client, "alice@example.com")

    response = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "alice@example.com"},
        json={"decision": "APPROVE"},
    )

    assert response.status_code == 403
    fetched = client.get(
        f"/v1/proposals/{proposal_id}",
        headers={"X-Test-Identity": "alice@example.com"},
    )
    assert fetched.json()["status"] == "PENDING"


def test_self_approval_is_rejected_independently_by_the_mcp() -> None:
    gateway = MemoryProposalGateway()
    proposal = gateway.submit(
        ProposalSubmission(
            type="ADD_ALERT",
            service_name="checkout",
            proposed_change={"alert_name": "A", "condition": "c"},
            rationale="r",
            evidence_references=[],
            source_thread_id="t",
            source_message_id="m",
            proposed_by="alice@example.com",
            originating_excerpt="",
            evidence=[],
        )
    )

    try:
        gateway.review(
            proposal.proposal_id,
            "alice@example.com",
            ReviewDecision.APPROVE,
            None,
        )
        raise AssertionError("expected self-approval to be rejected")
    except SelfApprovalError:
        pass
    assert gateway.get(proposal.proposal_id).status == "PENDING"


def test_non_reviewer_cannot_review() -> None:
    client = TestClient(create_test_app(groups=["viewers", "proposers"]))
    proposal_id = _submit(client, "alice@example.com")

    response = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )

    assert response.status_code == 403


def test_review_of_unknown_proposal_is_not_found() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))

    response = client.post(
        "/v1/proposals/missing/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )

    assert response.status_code == 404


def test_reviewing_a_non_pending_proposal_is_rejected() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    proposal_id = _submit(client, "alice@example.com")
    bob = {"X-Test-Identity": "bob@example.com"}
    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "APPROVE"},
    )

    second = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "APPROVE"},
    )

    assert second.status_code == 409
    assert (
        client.get(f"/v1/proposals/{proposal_id}", headers=bob).json()["status"]
        == "APPLIED"
    )


def test_forged_actor_field_and_unsupported_decision_are_rejected() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    proposal_id = _submit(client, "alice@example.com")
    bob = {"X-Test-Identity": "bob@example.com"}

    forged = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "APPROVE", "reviewed_by": "carol@example.com"},
    )
    assert forged.status_code == 422

    unsupported = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "MAYBE"},
    )
    assert unsupported.status_code == 422


def test_inbox_lists_and_filters_proposals_the_reviewer_may_review() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    checkout = _submit(client, "alice@example.com", service_name="checkout")
    _submit(client, "alice@example.com", service_name="payments")
    own = _submit(client, "bob@example.com", service_name="ledger")
    bob = {"X-Test-Identity": "bob@example.com"}

    inbox = client.get("/v1/proposals", headers=bob).json()
    ids = {p["proposal_id"] for p in inbox}
    assert own not in ids  # a reviewer never reviews their own proposal
    assert {checkout} <= ids

    by_service = client.get(
        "/v1/proposals", headers=bob, params={"service": "checkout"}
    )
    # 'service' is not a filter key; only exact params filter.
    assert by_service.status_code == 200
    filtered = client.get(
        "/v1/proposals",
        headers=bob,
        params={"service_name": "checkout", "status": "PENDING"},
    ).json()
    assert [p["proposal_id"] for p in filtered] == [checkout]

    by_proposer = client.get(
        "/v1/proposals",
        headers=bob,
        params={"proposed_by": "alice@example.com"},
    ).json()
    assert own not in {p["proposal_id"] for p in by_proposer}
    assert all(p["proposed_by"] == "alice@example.com" for p in by_proposer)

    by_type = client.get(
        "/v1/proposals", headers=bob, params={"type": "ADD_ALERT"}
    ).json()
    assert checkout in {p["proposal_id"] for p in by_type}


def test_review_package_excludes_the_full_source_conversation() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    alice = {"X-Test-Identity": "alice@example.com"}
    thread_id = client.post(
        "/v1/threads", headers=alice, json={"title": "checkout"}
    ).json()["id"]
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=alice,
        json={"message": "SECRET-PRIOR-CONTEXT about our internal outage"},
    )
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=alice,
        json={"message": "Does checkout alert on errors?"},
    )
    messages = client.get(
        f"/v1/threads/{thread_id}/messages", headers=alice
    ).json()
    latest = [m for m in messages if m["role"] == "assistant"][-1]
    proposal_id = client.post(
        "/v1/proposals",
        headers=alice,
        json={
            "type": "ADD_ALERT",
            "service_name": "checkout",
            "proposed_change": {
                "alert_name": "ErrorRateHigh",
                "condition": "error_rate > 0.05",
            },
            "rationale": "Missing alert.",
            "evidence_references": [{"kind": "INCIDENT", "value": "INC-1"}],
            "source_thread_id": thread_id,
            "source_message_id": latest["id"],
        },
    ).json()["proposal_id"]

    package = client.get(
        f"/v1/proposals/{proposal_id}",
        headers={"X-Test-Identity": "bob@example.com"},
    ).text

    assert "originating_excerpt" in package
    assert "SECRET-PRIOR-CONTEXT" not in package


def test_application_emits_applied_event_and_tolerates_pubsub_failure() -> None:
    publisher = MemoryEventPublisher()
    client = TestClient(create_test_app(groups=ALL_ROLES, publisher=publisher))
    proposal_id = _submit(client, "alice@example.com")
    publisher.events.clear()

    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )

    assert [e for e, _ in publisher.events] == ["KG_PROPOSAL_APPLIED"]

    class FailingPublisher:
        def publish(self, event_type, payload):
            del event_type, payload
            raise RuntimeError("Pub/Sub unavailable")

    resilient = TestClient(
        create_test_app(groups=ALL_ROLES, publisher=FailingPublisher())
    )
    other = _submit(resilient, "alice@example.com")
    applied = resilient.post(
        f"/v1/proposals/{other}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )
    assert applied.json()["status"] == "APPLIED"


def test_graph_mutation_primitive_is_not_model_callable() -> None:
    from apex_kg_console.chat import APPROVED_TOOLS

    for forbidden in (
        "apply_kg_proposal",
        "review_proposal",
        "submit_proposal",
        "query_graph",
    ):
        assert forbidden not in APPROVED_TOOLS
