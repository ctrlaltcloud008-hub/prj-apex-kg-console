"""Proposal submission policy, MCP gateway boundary, and audit events."""

import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from apex_kg_console.chat import ConversationStore
from apex_kg_console.models import (
    Actor,
    EvidenceReference,
    Proposal,
    ProposalStatus,
    ProposalType,
    ReviewDecision,
    ReviewProposalRequest,
    Role,
    SubmitProposalRequest,
)
from apex_kg_console.threads import ThreadRepository


class ProposalError(Exception):
    """Base class for proposal-policy failures mapped to HTTP responses."""


class NotAuthorizedError(ProposalError):
    """Raised when the actor lacks the capability for the operation."""


class SourceNotFoundError(ProposalError):
    """Raised when the source thread or message is not owned or absent."""


class GatewayUnavailableError(ProposalError):
    """Raised when the service-graph MCP cannot persist the proposal."""


class ProposalNotFoundError(ProposalError):
    """Raised when the referenced proposal does not exist."""


class SelfApprovalError(ProposalError):
    """Raised when a reviewer's identity equals the proposer's identity."""


class InvalidProposalStateError(ProposalError):
    """Raised when a proposal is not in a state that allows the operation."""


class ProposalSubmission(BaseModel):
    """The immutable payload the Agent API sends to the MCP for storage."""

    model_config = ConfigDict(frozen=True)

    type: ProposalType
    service_name: str
    proposed_change: dict[str, object]
    rationale: str
    evidence_references: list[EvidenceReference]
    source_thread_id: str
    source_message_id: str
    proposed_by: str
    originating_excerpt: str
    evidence: list[dict[str, object]]


class FieldChange(BaseModel):
    """One unambiguous before/after entry in a proposed-change diff."""

    model_config = ConfigDict(frozen=True)

    field: str
    current: object | None = None
    proposed: object | None = None


def diff_proposed_change(
    current: Mapping[str, object], proposed: Mapping[str, object]
) -> list[FieldChange]:
    """Returns the ordered before/after diff between current and proposed.

    An ADD correction has an empty current mapping, so every proposed field
    appears as an addition. An UPDATE correction shows only changed fields.
    """
    changes: list[FieldChange] = []
    for field in sorted(set(current) | set(proposed)):
        before = current.get(field)
        after = proposed.get(field)
        if before != after:
            changes.append(
                FieldChange(field=field, current=before, proposed=after)
            )
    return changes


def compute_baseline_fingerprint(
    service_name: str, subgraph: Mapping[str, object]
) -> str:
    """Computes a deterministic fingerprint of an affected service subgraph.

    This mirrors the MCP: the baseline reflects current graph state, not the
    immutable proposal. Collections are ordered deterministically so a
    semantically identical subgraph yields the same fingerprint regardless of
    key ordering, and a drifted subgraph yields a different one.
    """
    return compute_baseline_fingerprint_over({service_name: dict(subgraph)})


def compute_baseline_fingerprint_over(
    context: Mapping[str, Mapping[str, object]],
) -> str:
    """Fingerprints the combined subgraphs of one or more affected services.

    Dependency proposals span two services, so a relevant change on either
    side alters the fingerprint and invalidates a pending review.
    """
    canonical = json.dumps(
        {service: dict(subgraph) for service, subgraph in context.items()},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ProposalGateway(Protocol):
    """Typed service-graph MCP boundary for proposal lifecycle operations."""

    def submit(self, submission: ProposalSubmission) -> Proposal:
        """Persists an immutable proposal, returning it with baseline and id."""

    def get(self, proposal_id: str) -> Proposal | None:
        """Returns authoritative proposal state, or None when absent."""

    def list(self) -> list[Proposal]:
        """Returns all proposals in the store, newest first."""

    def review(
        self,
        proposal_id: str,
        reviewer: str,
        decision: ReviewDecision,
        reason: str | None,
    ) -> Proposal:
        """Applies a maker-checker decision inside one write transaction."""

    def retry(self, proposal_id: str, reviewer: str) -> Proposal:
        """Retries application of a reviewed APPLY_FAILED proposal."""


class MemoryProposalGateway:
    """Faithful in-memory double of the MCP proposal-lifecycle contract."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or (lambda: datetime.now(UTC))
        self._proposals: dict[str, Proposal] = {}
        self._subgraphs: dict[str, dict[str, object]] = {}
        self._apply_failures: dict[str, str] = {}
        self._applied_keys: set[str] = set()

    def set_subgraph(
        self, service_name: str, subgraph: Mapping[str, object]
    ) -> None:
        """Simulates the current affected subgraph for a service."""
        self._subgraphs[service_name] = dict(subgraph)

    def set_apply_failure(
        self, service_name: str, error_code: str = "graph_write_failed"
    ) -> None:
        """Makes the next application attempt for a service roll back."""
        self._apply_failures[service_name] = error_code

    def clear_apply_failure(self, service_name: str) -> None:
        """Lets a subsequent application attempt for a service succeed."""
        self._apply_failures.pop(service_name, None)

    def _subgraph(self, service_name: str) -> dict[str, object]:
        return self._subgraphs.get(service_name, {})

    def _baseline(self, proposal: "ProposalSubmission | Proposal") -> str:
        # The baseline reflects every affected service subgraph. Dependency
        # proposals include both the source and the target service context.
        context = {proposal.service_name: self._subgraph(proposal.service_name)}
        if proposal.type == ProposalType.ADD_DEPENDENCY:
            target = proposal.proposed_change.get("target_service")
            if isinstance(target, str):
                context[target] = self._subgraph(target)
        return compute_baseline_fingerprint_over(context)

    def submit(self, submission: ProposalSubmission) -> Proposal:
        proposal = Proposal(
            proposal_id=str(uuid4()),
            baseline_fingerprint=self._baseline(submission),
            status=ProposalStatus.PENDING,
            created_at=self._clock(),
            **submission.model_dump(),
        )
        self._proposals[proposal.proposal_id] = proposal
        return proposal

    def get(self, proposal_id: str) -> Proposal | None:
        return self._proposals.get(proposal_id)

    def list(self) -> list[Proposal]:
        return sorted(
            self._proposals.values(),
            key=lambda proposal: proposal.created_at,
            reverse=True,
        )

    def review(
        self,
        proposal_id: str,
        reviewer: str,
        decision: ReviewDecision,
        reason: str | None,
    ) -> Proposal:
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            raise ProposalNotFoundError(proposal_id)
        # Identity separation is enforced independently of the Agent API.
        if reviewer == proposal.proposed_by:
            raise SelfApprovalError("a proposer cannot review their proposal")
        if proposal.status != ProposalStatus.PENDING:
            raise InvalidProposalStateError(
                f"proposal is {proposal.status}, not reviewable"
            )
        now = self._clock()
        reviewed = proposal.model_copy(
            update={
                "reviewed_by": reviewer,
                "reviewed_at": now,
                "review_reason": reason,
            }
        )
        if decision == ReviewDecision.REJECT:
            updated = reviewed.model_copy(
                update={"status": ProposalStatus.REJECTED}
            )
        elif self._baseline(proposal) != (
            proposal.baseline_fingerprint
        ):
            # Baseline recomputed inside the write transaction has drifted.
            updated = reviewed.model_copy(
                update={"status": ProposalStatus.STALE}
            )
        else:
            updated = self._apply(reviewed, now)
        self._proposals[proposal_id] = updated
        return updated

    def retry(self, proposal_id: str, reviewer: str) -> Proposal:
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            raise ProposalNotFoundError(proposal_id)
        del reviewer  # retry re-runs an already reviewed application
        if proposal.status != ProposalStatus.APPLY_FAILED:
            raise InvalidProposalStateError(
                f"proposal is {proposal.status}, not retryable"
            )
        now = self._clock()
        if self._baseline(proposal) != (
            proposal.baseline_fingerprint
        ):
            # Baseline drifted since review; hand off to the stale experience.
            updated = proposal.model_copy(
                update={
                    "status": ProposalStatus.STALE,
                    "application_error": None,
                }
            )
        else:
            updated = self._apply(proposal, now)
        self._proposals[proposal_id] = updated
        return updated

    def _apply(self, proposal: Proposal, now: datetime) -> Proposal:
        """Attempts atomic application under a stable idempotency key."""
        key = proposal.proposal_id
        if key in self._applied_keys:
            # Already applied; a duplicate request is an idempotent no-op.
            return proposal.model_copy(
                update={
                    "status": ProposalStatus.APPLIED,
                    "applied_at": proposal.applied_at or now,
                    "application_error": None,
                }
            )
        failure = self._apply_failures.get(proposal.service_name)
        if failure is not None:
            # Graph mutations roll back; a separate safe error-recording
            # transaction records APPLY_FAILED with retry metadata only.
            return proposal.model_copy(
                update={
                    "status": ProposalStatus.APPLY_FAILED,
                    "application_error": {
                        "code": failure,
                        "retryable": True,
                        "idempotency_key": key,
                    },
                }
            )
        self._applied_keys.add(key)
        return proposal.model_copy(
            update={
                "status": ProposalStatus.APPLIED,
                "applied_at": now,
                "application_error": None,
            }
        )


class EventPublisher(Protocol):
    """Idempotent lifecycle-notification boundary; never workflow truth."""

    def publish(self, event_type: str, payload: Mapping[str, object]) -> None:
        """Publishes one lifecycle event."""


class MemoryEventPublisher:
    """Records published events for assertions and local development."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def publish(self, event_type: str, payload: Mapping[str, object]) -> None:
        self.events.append((event_type, dict(payload)))


class ProposalService:
    """Derives proposer identity and enforces submission policy."""

    def __init__(
        self,
        *,
        gateway: ProposalGateway,
        publisher: EventPublisher,
        threads: ThreadRepository,
        conversations: ConversationStore,
    ) -> None:
        self._gateway = gateway
        self._publisher = publisher
        self._threads = threads
        self._conversations = conversations

    def submit(
        self, actor: Actor, request: SubmitProposalRequest
    ) -> Proposal:
        """Validates ownership and authorization, then persists via the MCP."""
        if Role.PROPOSER not in actor.roles:
            raise NotAuthorizedError("proposer capability is required")
        thread = self._threads.get_for_owner(
            request.source_thread_id, actor.email
        )
        if thread is None:
            raise SourceNotFoundError("source thread is not owned or absent")
        message = self._conversations.get_message(
            request.source_thread_id, request.source_message_id
        )
        if message is None:
            raise SourceNotFoundError("source message is absent")
        submission = ProposalSubmission(
            type=request.type,
            service_name=request.service_name,
            proposed_change=request.proposed_change,
            rationale=request.rationale,
            evidence_references=request.evidence_references,
            source_thread_id=request.source_thread_id,
            source_message_id=request.source_message_id,
            proposed_by=actor.email,
            originating_excerpt=_excerpt(message),
            evidence=_evidence(message),
        )
        try:
            proposal = self._gateway.submit(submission)
        except Exception as error:
            raise GatewayUnavailableError(
                "service-graph MCP is unavailable"
            ) from error
        self._announce(proposal)
        return proposal

    def get(self, proposal_id: str) -> Proposal | None:
        """Returns authoritative proposal state from the MCP."""
        return self._gateway.get(proposal_id)

    def review(
        self,
        actor: Actor,
        proposal_id: str,
        request: ReviewProposalRequest,
    ) -> Proposal:
        """Derives reviewer identity and drives the MCP maker-checker path."""
        if Role.REVIEWER not in actor.roles:
            raise NotAuthorizedError("reviewer capability is required")
        proposal = self._gateway.get(proposal_id)
        if proposal is None:
            raise ProposalNotFoundError(proposal_id)
        # The interface disables self-approval; the Agent API rejects it
        # independently, and the MCP enforces it a third time.
        if proposal.proposed_by == actor.email:
            raise SelfApprovalError("a proposer cannot review their proposal")
        try:
            reviewed = self._gateway.review(
                proposal_id, actor.email, request.decision, request.reason
            )
        except ProposalError:
            raise
        except Exception as error:
            raise GatewayUnavailableError(
                "service-graph MCP is unavailable"
            ) from error
        self._announce_review(reviewed)
        return reviewed

    def retry_application(
        self, actor: Actor, proposal_id: str
    ) -> Proposal:
        """Retries a reviewed APPLY_FAILED proposal without re-approval."""
        if Role.REVIEWER not in actor.roles:
            raise NotAuthorizedError("reviewer capability is required")
        if self._gateway.get(proposal_id) is None:
            raise ProposalNotFoundError(proposal_id)
        try:
            result = self._gateway.retry(proposal_id, actor.email)
        except ProposalError:
            raise
        except Exception as error:
            raise GatewayUnavailableError(
                "service-graph MCP is unavailable"
            ) from error
        self._announce_review(result)
        return result

    def list(
        self,
        actor: Actor,
        *,
        status: ProposalStatus | None = None,
        service_name: str | None = None,
        proposal_type: ProposalType | None = None,
        proposed_by: str | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
    ) -> list[Proposal]:
        """Returns the reviewer's inbox: proposals they may review, filtered."""
        if Role.REVIEWER not in actor.roles:
            raise NotAuthorizedError("reviewer capability is required")
        results: list[Proposal] = []
        for proposal in self._gateway.list():
            # A reviewer may never review their own proposal, so the inbox
            # never surfaces it.
            if proposal.proposed_by == actor.email:
                continue
            if status is not None and proposal.status != status:
                continue
            if service_name is not None and (
                proposal.service_name != service_name
            ):
                continue
            if proposal_type is not None and proposal.type != proposal_type:
                continue
            if proposed_by is not None and proposal.proposed_by != proposed_by:
                continue
            if created_after is not None and (
                proposal.created_at < created_after
            ):
                continue
            if created_before is not None and (
                proposal.created_at > created_before
            ):
                continue
            results.append(proposal)
        return results

    def _announce(self, proposal: Proposal) -> None:
        self._publish("KG_PROPOSAL_SUBMITTED", proposal)

    def _announce_review(self, proposal: Proposal) -> None:
        event_type = _REVIEW_EVENTS.get(proposal.status)
        if event_type is not None:
            self._publish(event_type, proposal)

    def _publish(self, event_type: str, proposal: Proposal) -> None:
        # Publication is a best-effort notification. Failure must never undo
        # authoritative proposal state already persisted by the MCP.
        try:
            self._publisher.publish(
                event_type,
                {
                    "proposal_id": proposal.proposal_id,
                    "type": proposal.type,
                    "service_name": proposal.service_name,
                    "proposed_by": proposal.proposed_by,
                    "status": proposal.status,
                },
            )
        except Exception:
            return


_REVIEW_EVENTS: dict[ProposalStatus, str] = {
    ProposalStatus.APPLIED: "KG_PROPOSAL_APPLIED",
    ProposalStatus.REJECTED: "KG_PROPOSAL_REJECTED",
    ProposalStatus.STALE: "KG_PROPOSAL_STALE",
    ProposalStatus.APPLY_FAILED: "KG_PROPOSAL_APPLY_FAILED",
}


def _excerpt(message: Mapping[str, object]) -> str:
    text = message.get("text")
    if isinstance(text, str):
        return text
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _evidence(message: Mapping[str, object]) -> list[dict[str, object]]:
    evidence = message.get("evidence")
    return list(evidence) if isinstance(evidence, list) else []
