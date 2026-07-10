"""Behavior tests for proposal rejection and corrected replacement."""

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.proposals import MemoryEventPublisher

ALL_ROLES = ["viewers", "proposers", "reviewers"]


def _submit(
    client: TestClient,
    proposer: str,
    *,
    alert_name: str = "ErrorRateHigh",
    condition: str = "error_rate > 0.05",
) -> dict[str, object]:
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
                "alert_name": alert_name,
                "condition": condition,
            },
            "rationale": "Missing error-rate alert coverage.",
            "evidence_references": [{"kind": "INCIDENT", "value": "INC-1"}],
            "source_thread_id": thread_id,
            "source_message_id": message_id,
        },
    ).json()


def test_reviewer_rejects_pending_proposal_with_a_reason() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    proposal_id = _submit(client, "alice@example.com")["proposal_id"]

    rejected = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "REJECT", "reason": "Condition threshold is wrong."},
    )

    assert rejected.status_code == 200
    body = rejected.json()
    assert body["status"] == "REJECTED"
    assert body["reviewed_by"] == "bob@example.com"
    assert body["review_reason"] == "Condition threshold is wrong."
    assert body["applied_at"] is None


def test_rejection_requires_a_non_empty_reason() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    proposal_id = _submit(client, "alice@example.com")["proposal_id"]
    bob = {"X-Test-Identity": "bob@example.com"}

    missing = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "REJECT"},
    )
    assert missing.status_code == 422

    blank = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "REJECT", "reason": "   "},
    )
    assert blank.status_code == 422
    assert (
        client.get(f"/v1/proposals/{proposal_id}", headers=bob).json()["status"]
        == "PENDING"
    )


def test_self_rejection_and_invalid_state_are_rejected() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    proposal_id = _submit(client, "alice@example.com")["proposal_id"]

    self_review = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "alice@example.com"},
        json={"decision": "REJECT", "reason": "changed my mind"},
    )
    assert self_review.status_code == 403

    bob = {"X-Test-Identity": "bob@example.com"}
    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "REJECT", "reason": "wrong threshold"},
    )
    again = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "REJECT", "reason": "still wrong"},
    )
    assert again.status_code == 409


def test_rejected_proposal_retains_immutable_payload_and_history() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    original = _submit(client, "alice@example.com")
    proposal_id = original["proposal_id"]
    bob = {"X-Test-Identity": "bob@example.com"}

    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers=bob,
        json={"decision": "REJECT", "reason": "wrong threshold"},
    )

    stored = client.get(f"/v1/proposals/{proposal_id}", headers=bob).json()
    assert stored["status"] == "REJECTED"
    assert stored["proposed_change"] == original["proposed_change"]
    assert stored["baseline_fingerprint"] == original["baseline_fingerprint"]
    assert stored["evidence_references"] == original["evidence_references"]
    assert stored["originating_excerpt"] == original["originating_excerpt"]


def test_rejection_emits_event_and_tolerates_pubsub_failure() -> None:
    publisher = MemoryEventPublisher()
    client = TestClient(create_test_app(groups=ALL_ROLES, publisher=publisher))
    proposal_id = _submit(client, "alice@example.com")["proposal_id"]
    publisher.events.clear()

    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "REJECT", "reason": "wrong threshold"},
    )
    assert [e for e, _ in publisher.events] == ["KG_PROPOSAL_REJECTED"]

    class FailingPublisher:
        def publish(self, event_type, payload):
            del event_type, payload
            raise RuntimeError("Pub/Sub unavailable")

    resilient = TestClient(
        create_test_app(groups=ALL_ROLES, publisher=FailingPublisher())
    )
    other = _submit(resilient, "alice@example.com")["proposal_id"]
    response = resilient.post(
        f"/v1/proposals/{other}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "REJECT", "reason": "wrong threshold"},
    )
    assert response.json()["status"] == "REJECTED"


def test_proposer_submits_replacement_without_altering_the_original() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    alice = {"X-Test-Identity": "alice@example.com"}
    original = _submit(client, "alice@example.com")
    proposal_id = original["proposal_id"]
    client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "REJECT", "reason": "threshold too low"},
    )

    # The proposer seeds a corrected draft from the rejected payload and
    # submits it as a distinct new proposal against the current baseline.
    replacement_body = {
        "type": original["type"],
        "service_name": original["service_name"],
        "proposed_change": {
            "alert_name": "CheckoutErrorRateHigh",
            "condition": "error_rate > 0.02 for 5m",
        },
        "rationale": "Corrected the threshold per reviewer feedback.",
        "evidence_references": original["evidence_references"],
        "source_thread_id": original["source_thread_id"],
        "source_message_id": original["source_message_id"],
    }
    replacement = client.post(
        "/v1/proposals", headers=alice, json=replacement_body
    ).json()

    assert replacement["proposal_id"] != proposal_id
    assert replacement["status"] == "PENDING"
    # Same current subgraph, so the replacement carries the current baseline.
    assert (
        replacement["baseline_fingerprint"]
        == original["baseline_fingerprint"]
    )

    untouched = client.get(f"/v1/proposals/{proposal_id}", headers=alice).json()
    assert untouched["status"] == "REJECTED"
    assert untouched["proposed_change"] == original["proposed_change"]


def test_replacement_is_subject_to_the_same_submission_rules() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    alice = {"X-Test-Identity": "alice@example.com"}
    original = _submit(client, "alice@example.com")
    client.post(
        f"/v1/proposals/{original['proposal_id']}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "REJECT", "reason": "threshold too low"},
    )

    invalid_replacement = {
        "type": "ADD_ALERT",
        "service_name": "checkout",
        "proposed_change": {"alert_name": "A", "condition": "c"},
        "rationale": "Corrected.",
        "evidence_references": [],
        "source_thread_id": original["source_thread_id"],
        "source_message_id": original["source_message_id"],
    }
    response = client.post(
        "/v1/proposals", headers=alice, json=invalid_replacement
    )
    assert response.status_code == 422
