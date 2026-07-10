"""Behavior tests for the Agent API identity boundary."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from apex_kg_console.api import create_app
from apex_kg_console.auth import (
    Authenticator,
    RoleGroups,
    RoleResolver,
    StaticGroupMemberships,
)
from apex_kg_console.settings import Settings
from apex_kg_console.threads import MemoryThreadRepository


def test_verified_iap_identity_overrides_actor_fields_in_request_body() -> None:
    def verifier(assertion: str, audience: str) -> dict[str, object]:
        assert assertion == "signed-iap-token"
        assert audience == "/projects/123/global/backendServices/456"
        return {"email": "verified@example.com"}

    groups = RoleGroups("viewers", "proposers", "reviewers")
    authenticator = Authenticator(
        environment="production",
        mock_auth=False,
        audience="/projects/123/global/backendServices/456",
        verifier=verifier,
        roles=RoleResolver(StaticGroupMemberships(["viewers"]), groups),
    )
    app = create_app(
        settings=Settings(env="production"),
        repository=MemoryThreadRepository(),
        authenticator=authenticator,
    )
    client = TestClient(app)

    response = client.post(
        "/v1/threads",
        headers={"X-Goog-IAP-JWT-Assertion": "signed-iap-token"},
        json={"title": "Verified", "owner_email": "attacker@example.com"},
    )

    assert response.status_code == 201
    assert response.json()["owner_email"] == "verified@example.com"


def test_invalid_iap_assertion_is_rejected() -> None:
    def verifier(assertion: str, audience: str) -> dict[str, object]:
        del assertion, audience
        raise ValueError("bad signature")

    groups = RoleGroups("viewers", "proposers", "reviewers")
    app = create_app(
        settings=Settings(env="production"),
        repository=MemoryThreadRepository(),
        authenticator=Authenticator(
            environment="production",
            mock_auth=False,
            audience="expected-audience",
            verifier=verifier,
            roles=RoleResolver(StaticGroupMemberships(["viewers"]), groups),
        ),
    )

    response = TestClient(app).get(
        "/v1/threads",
        headers={"X-Goog-IAP-JWT-Assertion": "forged"},
    )

    assert response.status_code == 401


def test_production_configuration_rejects_mock_authentication() -> None:
    with pytest.raises(ValidationError, match="MOCK_AUTH"):
        Settings(env="production", mock_auth=True)


def test_agent_api_fails_closed_when_group_lookup_is_unavailable() -> None:
    class UnavailableMemberships:
        def groups_for(self, email: str) -> list[str]:
            del email
            raise RuntimeError("unavailable")

    groups = RoleGroups("viewers", "proposers", "reviewers")
    app = create_app(
        settings=Settings(env="production"),
        repository=MemoryThreadRepository(),
        authenticator=Authenticator(
            environment="production",
            mock_auth=False,
            audience="audience",
            verifier=lambda assertion, audience: {"email": "alice@example.com"},
            roles=RoleResolver(UnavailableMemberships(), groups),
        ),
    )

    response = TestClient(app).get(
        "/v1/threads",
        headers={"X-Goog-IAP-JWT-Assertion": "valid"},
    )

    assert response.status_code == 503


def test_production_does_not_accept_local_identity_header() -> None:
    groups = RoleGroups("viewers", "proposers", "reviewers")
    app = create_app(
        settings=Settings(env="production"),
        repository=MemoryThreadRepository(),
        authenticator=Authenticator(
            environment="production",
            mock_auth=False,
            audience="audience",
            verifier=lambda assertion, audience: {"email": "alice@example.com"},
            roles=RoleResolver(StaticGroupMemberships(["viewers"]), groups),
        ),
    )

    response = TestClient(app).get(
        "/v1/threads",
        headers={"X-Test-Identity": "alice@example.com"},
    )

    assert response.status_code == 401
