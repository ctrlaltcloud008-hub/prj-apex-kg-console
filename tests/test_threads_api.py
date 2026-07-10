"""Behavior tests for authenticated thread operations."""

from datetime import datetime

from fastapi.testclient import TestClient

from apex_kg_console.api import create_test_app


def test_authenticated_viewer_creates_and_lists_owned_thread() -> None:
    client = TestClient(create_test_app())

    created = client.post(
        "/v1/threads",
        headers={"X-Test-Identity": "alice@example.com"},
        json={"title": "Checkout investigation"},
    )

    assert created.status_code == 201
    assert created.json()["title"] == "Checkout investigation"
    listed = client.get(
        "/v1/threads",
        headers={"X-Test-Identity": "alice@example.com"},
    )
    assert listed.status_code == 200
    assert listed.json() == [created.json()]


def test_owner_opens_renames_and_deletes_thread() -> None:
    client = TestClient(create_test_app())
    headers = {"X-Test-Identity": "alice@example.com"}
    created = client.post(
        "/v1/threads", headers=headers, json={"title": "Initial"}
    ).json()

    opened = client.get(f"/v1/threads/{created['id']}", headers=headers)
    assert opened.status_code == 200
    renamed = client.patch(
        f"/v1/threads/{created['id']}",
        headers=headers,
        json={"title": "Renamed"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed"
    assert (
        client.delete(
            f"/v1/threads/{created['id']}", headers=headers
        ).status_code
        == 204
    )
    assert (
        client.get(f"/v1/threads/{created['id']}", headers=headers).status_code
        == 404
    )


def test_non_owner_cannot_discover_read_rename_or_delete_thread() -> None:
    client = TestClient(create_test_app())
    alice = {"X-Test-Identity": "alice@example.com"}
    bob = {"X-Test-Identity": "bob@example.com"}
    created = client.post(
        "/v1/threads", headers=alice, json={"title": "Private"}
    ).json()

    assert client.get("/v1/threads", headers=bob).json() == []
    path = f"/v1/threads/{created['id']}"
    assert client.get(path, headers=bob).status_code == 404
    assert (
        client.patch(path, headers=bob, json={"title": "Stolen"}).status_code
        == 404
    )
    assert client.delete(path, headers=bob).status_code == 404
    assert client.get(path, headers=alice).json()["title"] == "Private"


def test_thread_expiry_is_ninety_days_after_last_update() -> None:
    client = TestClient(create_test_app())
    headers = {"X-Test-Identity": "alice@example.com"}
    created = client.post(
        "/v1/threads", headers=headers, json={"title": "Expiring"}
    ).json()

    created_at = datetime.fromisoformat(created["created_at"])
    expires_at = datetime.fromisoformat(created["expires_at"])

    assert (expires_at - created_at).days == 90
    assert created["owner_email"] == "alice@example.com"
