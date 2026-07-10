"""Behavior tests for the ADD_DEPENDENCY proposal type."""

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app
from apex_kg_console.proposals import MemoryProposalGateway

ALL_ROLES = ["viewers", "proposers", "reviewers"]
VALID_DEPENDENCY = {
    "target_service": "payments",
    "relationship": "DEPENDS_ON",
    "transport": "grpc",
    "topic": None,
}


def _source(client: TestClient, headers: dict[str, str]) -> tuple[str, str]:
    thread_id = client.post(
        "/v1/threads", headers=headers, json={"title": "checkout"}
    ).json()["id"]
    client.post(
        f"/v1/threads/{thread_id}/messages",
        headers=headers,
        json={"message": "Does checkout depend on payments?"},
    )
    message_id = next(
        m["id"]
        for m in client.get(
            f"/v1/threads/{thread_id}/messages", headers=headers
        ).json()
        if m["role"] == "assistant"
    )
    return thread_id, message_id


def _dependency_submission(
    thread_id: str,
    message_id: str,
    *,
    service_name: str = "checkout",
    change: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "type": "ADD_DEPENDENCY",
        "service_name": service_name,
        "proposed_change": change if change is not None
        else dict(VALID_DEPENDENCY),
        "rationale": "Checkout calls payments but the edge is missing.",
        "evidence_references": [{"kind": "COMMIT", "value": "abc123"}],
        "source_thread_id": thread_id,
        "source_message_id": message_id,
    }


def test_add_dependency_submission_and_application_reuse_the_workflow() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)

    created = client.post(
        "/v1/proposals",
        headers=headers,
        json=_dependency_submission(thread_id, message_id),
    )
    assert created.status_code == 201
    body = created.json()
    assert body["proposed_change"]["target_service"] == "payments"

    applied = client.post(
        f"/v1/proposals/{body['proposal_id']}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )
    assert applied.json()["status"] == "APPLIED"


def test_self_dependency_and_malformed_change_are_rejected() -> None:
    client = TestClient(create_test_app(groups=ALL_ROLES))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)

    def submit(body: dict[str, object]) -> int:
        return client.post(
            "/v1/proposals", headers=headers, json=body
        ).status_code

    self_dep = {**VALID_DEPENDENCY, "target_service": "checkout"}
    assert submit(
        _dependency_submission(thread_id, message_id, change=self_dep)
    ) == 422

    missing_target = {
        "relationship": "DEPENDS_ON",
        "transport": "grpc",
    }
    assert submit(
        _dependency_submission(thread_id, message_id, change=missing_target)
    ) == 422

    bad_relationship = {**VALID_DEPENDENCY, "relationship": "TALKS_TO"}
    assert submit(
        _dependency_submission(thread_id, message_id, change=bad_relationship)
    ) == 422

    extra_field = {**VALID_DEPENDENCY, "weight": 5}
    assert submit(
        _dependency_submission(thread_id, message_id, change=extra_field)
    ) == 422

    no_reference = _dependency_submission(thread_id, message_id)
    no_reference["evidence_references"] = []
    assert submit(no_reference) == 422


def test_dependency_baseline_covers_both_source_and_target_services() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)
    proposal_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_dependency_submission(thread_id, message_id),
    ).json()["proposal_id"]

    # A change to the *target* service (not the source) must make it stale.
    gateway.set_subgraph("payments", {"topology_version": 2})
    reviewed = client.post(
        f"/v1/proposals/{proposal_id}/review",
        headers={"X-Test-Identity": "bob@example.com"},
        json={"decision": "APPROVE"},
    )
    assert reviewed.json()["status"] == "STALE"


def test_dependency_reuses_reject_failure_and_retry_behavior() -> None:
    gateway = MemoryProposalGateway()
    client = TestClient(create_test_app(groups=ALL_ROLES, gateway=gateway))
    headers = {"X-Test-Identity": "alice@example.com"}
    thread_id, message_id = _source(client, headers)
    bob = {"X-Test-Identity": "bob@example.com"}

    # Reject path.
    rejected_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_dependency_submission(thread_id, message_id),
    ).json()["proposal_id"]
    rejected = client.post(
        f"/v1/proposals/{rejected_id}/review",
        headers=bob,
        json={"decision": "REJECT", "reason": "wrong transport"},
    )
    assert rejected.json()["status"] == "REJECTED"

    # Application failure then successful retry.
    retry_id = client.post(
        "/v1/proposals",
        headers=headers,
        json=_dependency_submission(thread_id, message_id),
    ).json()["proposal_id"]
    gateway.set_apply_failure("checkout")
    failed = client.post(
        f"/v1/proposals/{retry_id}/review",
        headers=bob,
        json={"decision": "APPROVE"},
    )
    assert failed.json()["status"] == "APPLY_FAILED"
    gateway.clear_apply_failure("checkout")
    retried = client.post(
        f"/v1/proposals/{retry_id}/retry-application", headers=bob
    )
    assert retried.json()["status"] == "APPLIED"
