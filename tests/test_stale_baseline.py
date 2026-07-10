"""Behavior tests for stale-baseline protection at approval time."""

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.proposals import (
    MemoryEventPublisher,
    MemoryProposalGateway,
    compute_baseline_fingerprint,
)

ALL_ROLES = ["viewers", "proposers", "reviewers"]
DRIFTED = {"topology_version": 2}


def _submit(client: TestClient, proposer: str) -> dict[str, object]:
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
    ).json()


def test_approval_after_baseline_drift_is_stale_not_applied() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    original = _submit(client, "alice@example.com")

    # The affected subgraph changes after submission but before approval.
    gateway.set_subgraph("checkout", DRIFTED)

    reviewed = client.post(
        f"/v1/proposals/{original['proposal_id']}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    ).json()

    assert reviewed["status"] == "STALE"
    assert reviewed["reviewed_by"] == "bob@example.com"
    assert reviewed["reviewed_at"] is not None
    assert reviewed["applied_at"] is None
    # The Console preserves the fingerprint from submission unchanged.
    assert (
        reviewed["baseline_fingerprint"]
        == original["baseline_fingerprint"]
    )


def test_stale_transition_emits_stale_event() -> None:
    gateway = MemoryProposalGateway()
    publisher = MemoryEventPublisher()
    client = TestClient(
        create_test_app(
            groups=ALL_ROLES, gateway=gateway, publisher=publisher
        )
    )
    proposal_id = _submit(client, "alice@example.com")["proposal_id"]
    gateway.set_subgraph("checkout", DRIFTED)
    publisher.events.clear()

    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )

    assert [e for e, _ in publisher.events] == ["KG_PROPOSAL_STALE"]


def test_stale_event_failure_does_not_change_authoritative_state() -> None:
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
    proposal_id = _submit(client, "alice@example.com")["proposal_id"]
    gateway.set_subgraph("checkout", DRIFTED)

    reviewed = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )
    assert reviewed.json()["status"] == "STALE"


def test_stale_proposal_is_immutable_and_never_auto_rebased() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    original = _submit(client, "alice@example.com")
    proposal_id = original["proposal_id"]
    gateway.set_subgraph("checkout", DRIFTED)
    bob = {"X-Test-Identity": "bob@example.com"}
    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "APPROVE"},
    )

    stored = client.get(f"/v1/proposals/{proposal_id}", headers=bob).json()
    assert stored["status"] == "STALE"
    assert stored["proposed_change"] == original["proposed_change"]
    assert stored["baseline_fingerprint"] == original["baseline_fingerprint"]

    # A stale proposal cannot be approved into the graph on a second attempt.
    retry = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "APPROVE"},
    )
    assert retry.status_code == 409


def test_proposer_regenerates_against_current_authoritative_baseline() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    original = _submit(client, "alice@example.com")
    gateway.set_subgraph("checkout", DRIFTED)
    client.post(
        f"/v1/proposals/{original['proposal_id']}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )

    replacement = _submit(client, "alice@example.com")

    assert replacement["proposal_id"] != original["proposal_id"]
    assert replacement["status"] == "PENDING"
    assert replacement["baseline_fingerprint"] == (
        compute_baseline_fingerprint("checkout", DRIFTED)
    )
    assert (
        replacement["baseline_fingerprint"]
        != original["baseline_fingerprint"]
    )
