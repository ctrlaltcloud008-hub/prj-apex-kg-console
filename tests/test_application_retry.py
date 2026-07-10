"""Behavior tests for application failure and idempotent retry."""

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.proposals import (
    MemoryEventPublisher,
    MemoryProposalGateway,
)

ALL_ROLES = ["viewers", "proposers", "reviewers"]


def _submit(client: TestClient, proposer: str) -> str:
    headers = {"X-Test-Identity": proposer}
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "checkout"}
    ).json()["id"]
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "Does checkout alert on errors?"},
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
            "service_name": "checkout",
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


def _approve(client: TestClient, proposal_id: str) -> dict[str, object]:
    return client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    ).json()


def test_application_failure_is_apply_failed_with_safe_metadata() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    proposal_id = _submit(client, "alice@example.com")
    gateway.set_apply_failure("checkout", "graph_write_failed")

    applied = _approve(client, proposal_id)

    assert applied["status"] == "APPLY_FAILED"
    assert applied["applied_at"] is None
    error = applied["application_error"]
    assert error["code"] == "graph_write_failed"
    assert error["retryable"] is True
    # Only safe metadata is exposed: no raw payloads or credentials.
    assert set(error) <= {"code", "retryable", "idempotency_key"}


def test_apply_failure_emits_apply_failed_event() -> None:
    gateway = MemoryProposalGateway()
    publisher = MemoryEventPublisher()
    client = TestClient(
        create_test_app(
            groups=ALL_ROLES, gateway=gateway, publisher=publisher
        )
    )
    proposal_id = _submit(client, "alice@example.com")
    gateway.set_apply_failure("checkout")
    publisher.events.clear()

    _approve(client, proposal_id)

    assert [e for e, _ in publisher.events] == ["KG_PROPOSAL_APPLY_FAILED"]


def test_authorized_reviewer_retries_apply_failed_without_reapproval() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    proposal_id = _submit(client, "alice@example.com")
    gateway.set_apply_failure("checkout")
    _approve(client, proposal_id)

    gateway.clear_apply_failure("checkout")  # transient failure resolves
    retried = client.post(
        f"/v1/proposals/{proposal_id}/retry-application",
        headers={"X-Test-Identity": "bob@example.com"},
    )

    assert retried.status_code == 200
    body = retried.json()
    assert body["status"] == "APPLIED"
    assert body["applied_at"] is not None
    assert body["application_error"] is None


def test_retry_requires_reviewer_and_apply_failed_state() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    proposal_id = _submit(client, "alice@example.com")

    # A PENDING proposal is not retryable.
    pending_retry = client.post(
        f"/v1/proposals/{proposal_id}/retry-application",
        headers={"X-Test-Identity": "bob@example.com"},
    )
    assert pending_retry.status_code == 409

    gateway.set_apply_failure("checkout")
    _approve(client, proposal_id)
    # A non-reviewer cannot retry.
    non_reviewer = TestClient(
        create_test_app(groups=["viewers", "proposers"], gateway=gateway)
    )
    denied = non_reviewer.post(
        f"/v1/proposals/{proposal_id}/retry-application",
        headers={"X-Test-Identity": "carol@example.com"},
    )
    assert denied.status_code == 403


def test_retry_after_success_is_conflict_and_never_duplicates() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    proposal_id = _submit(client, "alice@example.com")
    gateway.set_apply_failure("checkout")
    _approve(client, proposal_id)
    gateway.clear_apply_failure("checkout")
    bob = {"X-Test-Identity": "bob@example.com"}
    client.post(
        f"/v1/proposals/{proposal_id}/retry-application", headers=bob
    )

    # A repeated retry after success is a no-op conflict, not a second write.
    repeat = client.post(
        f"/v1/proposals/{proposal_id}/retry-application", headers=bob
    )
    assert repeat.status_code == 409
    assert len(gateway._applied_keys) == 1


def test_baseline_drift_during_retry_is_handled_as_stale() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    proposal_id = _submit(client, "alice@example.com")
    gateway.set_apply_failure("checkout")
    _approve(client, proposal_id)

    # The subgraph drifts before the retry is attempted.
    gateway.set_subgraph("checkout", {"topology_version": 2})
    bob = {"X-Test-Identity": "bob@example.com"}
    retried = client.post(
        f"/v1/proposals/{proposal_id}/retry-application", headers=bob
    )
    assert retried.json()["status"] == "STALE"

    # A stale proposal cannot be retried again.
    again = client.post(
        f"/v1/proposals/{proposal_id}/retry-application", headers=bob
    )
    assert again.status_code == 409


def test_ambiguous_mcp_failure_never_reports_applied() -> None:
    class TimingOutGateway(MemoryProposalGateway):
        def review(self, proposal_id, reviewer, decision, reason):
            raise RuntimeError("MCP application timed out")

    gateway = TimingOutGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    proposal_id = _submit(client, "alice@example.com")

    response = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )
    assert response.status_code == 503
    # Authoritative state is refreshed from the MCP and is not APPLIED.
    refreshed = client.get(
        f"/v1/proposals/{proposal_id}",
        headers={"X-Test-Identity": "bob@example.com"},
    )
    assert refreshed.json()["status"] == "PENDING"


def test_successful_retry_emits_applied_and_tolerates_pubsub_failure() -> None:
    class FailingPublisher:
        def publish(self, event_type, payload):
            del event_type, payload
            raise RuntimeError("Pub/Sub unavailable")

    gateway = MemoryProposalGateway()
    client = TestClient(
        create_test_app(
            groups=ALL_ROLES, gateway=gateway, publisher=FailingPublisher()
        )
    )
    proposal_id = _submit(client, "alice@example.com")
    gateway.set_apply_failure("checkout")
    _approve(client, proposal_id)
    gateway.clear_apply_failure("checkout")

    retried = client.post(
        f"/v1/proposals/{proposal_id}/retry-application",
        headers={"X-Test-Identity": "bob@example.com"},
    )
    assert retried.json()["status"] == "APPLIED"
