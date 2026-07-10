"""Authentication and managed-group authorization boundaries."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import google.auth
from fastapi import HTTPException, Request, status
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from apex_kg_console.models import Actor, Role


class AssertionVerifier(Protocol):
    """Verifies an IAP assertion and returns its claims."""

    def __call__(self, assertion: str, audience: str) -> dict[str, object]:
        """Returns verified claims or raises when verification fails."""


class GroupMemberships(Protocol):
    """Managed identity boundary for group membership."""

    def groups_for(self, email: str) -> Iterable[str]:
        """Returns managed groups for an identity or raises if unavailable."""


class GoogleIapVerifier:
    """Cryptographically verifies Google IAP JWT assertions."""

    def __init__(self) -> None:
        self._request = google_requests.Request()

    def __call__(self, assertion: str, audience: str) -> dict[str, object]:
        return id_token.verify_token(
            assertion,
            self._request,
            audience=audience,
            certs_url="https://www.gstatic.com/iap/verify/public_key",
        )


class UnavailableGroupMemberships:
    """Fail-closed default used until a production provider is configured."""

    def groups_for(self, email: str) -> Iterable[str]:
        del email
        raise RuntimeError("Managed group lookup is unavailable")


class GoogleCloudIdentityMemberships:
    """Reads transitive Google Group memberships from Cloud Identity."""

    _ENDPOINT = (
        "https://cloudidentity.googleapis.com/v1/groups/-/memberships:"
        "searchTransitiveGroups"
    )
    _SCOPES = (
        "https://www.googleapis.com/auth/cloud-identity.groups.readonly",
    )

    def __init__(self, session: object | None = None) -> None:
        if session is None:
            credentials, _ = google.auth.default(scopes=self._SCOPES)
            session = google_requests.AuthorizedSession(credentials)
        self._session = session

    def groups_for(self, email: str) -> Iterable[str]:
        groups: list[str] = []
        page_token = ""
        while True:
            params = {
                "query": f"member_key_id == '{email}'",
                "page_size": 200,
            }
            if page_token:
                params["page_token"] = page_token
            response = self._session.get(
                self._ENDPOINT,
                params=params,
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            for membership in payload.get("memberships", []):
                group_key = membership.get("groupKey", {})
                group_id = group_key.get("id")
                if isinstance(group_id, str):
                    groups.append(group_id)
            page_token = payload.get("nextPageToken", "")
            if not page_token:
                return groups


class StaticGroupMemberships:
    """Deterministic memberships for local development and tests."""

    def __init__(self, groups: Iterable[str]) -> None:
        self._groups = tuple(groups)

    def groups_for(self, email: str) -> Iterable[str]:
        del email
        return self._groups


@dataclass(frozen=True)
class RoleGroups:
    """Configured group-to-capability mapping."""

    viewer: str
    proposer: str
    reviewer: str


class RoleResolver:
    """Resolves overlapping roles with a short successful-result cache."""

    def __init__(
        self,
        memberships: GroupMemberships,
        groups: RoleGroups,
        *,
        ttl: timedelta = timedelta(minutes=5),
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._memberships = memberships
        self._groups = groups
        self._ttl = ttl
        self._clock = clock or (lambda: datetime.now(UTC))
        self._cache: dict[str, tuple[datetime, frozenset[Role]]] = {}

    def roles_for(self, email: str) -> frozenset[Role]:
        now = self._clock()
        cached = self._cache.get(email)
        if cached is not None and cached[0] > now:
            return cached[1]
        memberships = set(self._memberships.groups_for(email))
        mapping = {
            Role.VIEWER: self._groups.viewer,
            Role.PROPOSER: self._groups.proposer,
            Role.REVIEWER: self._groups.reviewer,
        }
        roles = frozenset(
            role for role, group in mapping.items() if group in memberships
        )
        self._cache[email] = (now + self._ttl, roles)
        return roles


class Authenticator:
    """Derives an actor from IAP, or explicit local-only test identity."""

    def __init__(
        self,
        *,
        environment: str,
        mock_auth: bool,
        audience: str,
        verifier: AssertionVerifier,
        roles: RoleResolver,
    ) -> None:
        if environment != "local" and mock_auth:
            raise ValueError("Mock authentication is permitted only in local")
        self._environment = environment
        self._mock_auth = mock_auth
        self._audience = audience
        self._verifier = verifier
        self._roles = roles

    def actor_for(self, request: Request) -> Actor:
        if self._environment == "local" and self._mock_auth:
            email = request.headers.get("X-Test-Identity")
            if not email:
                self._unauthorized()
        else:
            assertion = request.headers.get("X-Goog-IAP-JWT-Assertion")
            if not assertion:
                self._unauthorized()
            try:
                claims = self._verifier(assertion, self._audience)
                email_claim = claims.get("email")
                email = email_claim if isinstance(email_claim, str) else None
            except Exception as error:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid authentication assertion",
                ) from error
            if not email:
                self._unauthorized()
        try:
            roles = self._roles.roles_for(email)
        except Exception as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authorization is temporarily unavailable",
            ) from error
        if Role.VIEWER not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN)
        return Actor(email=email, roles=roles)

    @staticmethod
    def _unauthorized() -> None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
