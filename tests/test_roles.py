"""Behavior tests for managed-group role resolution."""

from datetime import UTC, datetime, timedelta

import pytest

from apex_kg_console.auth import (
    GoogleCloudIdentityMemberships,
    RoleGroups,
    RoleResolver,
    StaticGroupMemberships,
)
from apex_kg_console.models import Role


def test_managed_group_capabilities_may_overlap() -> None:
    resolver = RoleResolver(
        StaticGroupMemberships(["kg-viewers", "kg-reviewers"]),
        RoleGroups("kg-viewers", "kg-proposers", "kg-reviewers"),
    )

    assert resolver.roles_for("alice@example.com") == frozenset(
        {Role.VIEWER, Role.REVIEWER}
    )


def test_role_lookup_uses_fresh_cache_then_fails_closed_after_expiry() -> None:
    class OneSuccessMemberships:
        def __init__(self) -> None:
            self.calls = 0

        def groups_for(self, email: str) -> list[str]:
            del email
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("identity provider unavailable")
            return ["kg-viewers"]

    now = [datetime(2026, 7, 4, tzinfo=UTC)]
    memberships = OneSuccessMemberships()
    resolver = RoleResolver(
        memberships,
        RoleGroups("kg-viewers", "kg-proposers", "kg-reviewers"),
        ttl=timedelta(minutes=5),
        clock=lambda: now[0],
    )

    assert resolver.roles_for("alice@example.com") == frozenset({Role.VIEWER})
    assert resolver.roles_for("alice@example.com") == frozenset({Role.VIEWER})
    assert memberships.calls == 1
    now[0] += timedelta(minutes=6)
    with pytest.raises(RuntimeError, match="unavailable"):
        resolver.roles_for("alice@example.com")


def test_cloud_identity_memberships_are_mapped_to_configured_groups() -> None:
    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "memberships": [
                    {"groupKey": {"id": "kg-viewers@example.com"}},
                    {"groupKey": {"id": "kg-reviewers@example.com"}},
                ]
            }

    class Session:
        def get(self, url: str, **kwargs: object) -> Response:
            assert "searchTransitiveGroups" in url
            assert kwargs["params"] == {
                "query": "member_key_id == 'alice@example.com'",
                "page_size": 200,
            }
            return Response()

    resolver = RoleResolver(
        GoogleCloudIdentityMemberships(Session()),
        RoleGroups(
            "kg-viewers@example.com",
            "kg-proposers@example.com",
            "kg-reviewers@example.com",
        ),
    )

    assert resolver.roles_for("alice@example.com") == frozenset(
        {Role.VIEWER, Role.REVIEWER}
    )
