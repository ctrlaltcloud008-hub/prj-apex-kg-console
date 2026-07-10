"""Public data models for Console threads and identities."""

from datetime import datetime
from enum import StrEnum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class Role(StrEnum):
    """A capability granted through managed group membership."""

    VIEWER = "viewer"
    PROPOSER = "proposer"
    REVIEWER = "reviewer"


class Actor(BaseModel):
    """A verified user and their overlapping capabilities."""

    email: str
    roles: frozenset[Role]


class Thread(BaseModel):
    """An owner-only investigation thread."""

    model_config = ConfigDict(frozen=True)

    id: str
    owner_email: str
    title: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime


class CreateThreadRequest(BaseModel):
    """User-controlled fields accepted when creating a thread."""

    title: str = Field(min_length=1, max_length=200)


class RenameThreadRequest(BaseModel):
    """User-controlled fields accepted when renaming a thread."""

    title: str = Field(min_length=1, max_length=200)


class CreateResponseRequest(BaseModel):
    """A user question submitted to an owned investigation thread."""

    message: str = Field(min_length=1, max_length=10_000)


class ProposalType(StrEnum):
    """A supported typed graph correction. Version 1 adds these one by one."""

    ADD_ALERT = "ADD_ALERT"
    UPDATE_SLO = "UPDATE_SLO"
    ADD_DEPENDENCY = "ADD_DEPENDENCY"
    ADD_STATE_TRANSITION = "ADD_STATE_TRANSITION"


class ProcessingState(StrEnum):
    """A supported workflow state a pipeline service can move between."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    PACKAGED = "PACKAGED"
    PUBLISHED = "PUBLISHED"
    FAILED = "FAILED"


class PipelineStage(StrEnum):
    """A supported Apex video-pipeline stage that can carry an SLO."""

    INGEST = "INGEST"
    TRANSCODE = "TRANSCODE"
    PACKAGE = "PACKAGE"
    PUBLISH = "PUBLISH"


class ProposalStatus(StrEnum):
    """The authoritative lifecycle state owned by the service-graph MCP."""

    PENDING = "PENDING"
    REJECTED = "REJECTED"
    STALE = "STALE"
    APPLIED = "APPLIED"
    APPLY_FAILED = "APPLY_FAILED"


class ReferenceKind(StrEnum):
    """The kind of auditable external reference attached to a proposal."""

    INCIDENT = "INCIDENT"
    TICKET = "TICKET"
    REPOSITORY = "REPOSITORY"
    COMMIT = "COMMIT"
    OTHER = "OTHER"


class EvidenceReference(BaseModel):
    """An auditable external reference stored but never fetched by the model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ReferenceKind
    value: str = Field(min_length=1)
    label: str | None = None


class AddAlertChange(BaseModel):
    """Strict proposed-change schema for an ADD_ALERT correction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alert_name: str = Field(min_length=1)
    condition: str = Field(min_length=1)


class UpdateSloChange(BaseModel):
    """Strict proposed-change schema for an UPDATE_SLO correction.

    Every service-stage SLO target is required and numerically bounded so the
    mutation is unambiguous and carries no free-form data.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: PipelineStage
    processing_time_seconds: float = Field(gt=0)
    error_rate: float = Field(ge=0, le=1)
    backlog_items: int = Field(ge=0)
    throughput_per_second: float = Field(gt=0)


class DependencyRelationship(StrEnum):
    """A supported directed relationship between two services."""

    DEPENDS_ON = "DEPENDS_ON"
    CALLS = "CALLS"
    PUBLISHES_TO = "PUBLISHES_TO"
    CONSUMES_FROM = "CONSUMES_FROM"


class AddDependencyChange(BaseModel):
    """Strict proposed-change schema for an ADD_DEPENDENCY correction.

    The source service is the proposal's `service_name`; this change carries
    the target service and the strict relationship details.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_service: str = Field(min_length=1)
    relationship: DependencyRelationship
    transport: str = Field(min_length=1)
    topic: str | None = None


class AddStateTransitionChange(BaseModel):
    """Strict proposed-change schema for an ADD_STATE_TRANSITION correction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    from_state: ProcessingState
    to_state: ProcessingState

    @model_validator(mode="after")
    def reject_identical_states(self) -> "AddStateTransitionChange":
        if self.from_state == self.to_state:
            raise ValueError("a transition must change the state")
        return self


PROPOSED_CHANGE_SCHEMAS: dict[ProposalType, type[BaseModel]] = {
    ProposalType.ADD_ALERT: AddAlertChange,
    ProposalType.UPDATE_SLO: UpdateSloChange,
    ProposalType.ADD_DEPENDENCY: AddDependencyChange,
    ProposalType.ADD_STATE_TRANSITION: AddStateTransitionChange,
}


def validate_proposed_change(
    proposal_type: ProposalType,
    service_name: str,
    proposed_change: dict[str, object],
) -> None:
    """Validates a proposed change against its type-specific strict schema.

    Also enforces cross-field rules that need the source service, such as
    rejecting a self-dependency for ADD_DEPENDENCY.
    """
    schema = PROPOSED_CHANGE_SCHEMAS.get(proposal_type)
    if schema is None:
        raise ValueError(f"unsupported proposal type: {proposal_type}")
    validated = schema.model_validate(proposed_change)
    if proposal_type == ProposalType.ADD_DEPENDENCY and (
        validated.target_service == service_name
    ):
        raise ValueError("a service cannot depend on itself")


class ProposalDraft(BaseModel):
    """A schema-constrained typed correction drafted by the model."""

    model_config = ConfigDict(extra="forbid")

    type: ProposalType
    service_name: str = Field(min_length=1)
    proposed_change: dict[str, object]
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def reject_invalid_change(self) -> "ProposalDraft":
        validate_proposed_change(
            self.type, self.service_name, self.proposed_change
        )
        return self


class SubmitProposalRequest(BaseModel):
    """Explicit submission payload; proposer identity is never included."""

    model_config = ConfigDict(extra="forbid")

    type: ProposalType
    service_name: str = Field(min_length=1)
    proposed_change: dict[str, object]
    rationale: str = Field(min_length=1)
    evidence_references: list[EvidenceReference] = Field(min_length=1)
    source_thread_id: str = Field(min_length=1)
    source_message_id: str = Field(min_length=1)

    @field_validator("rationale")
    @classmethod
    def reject_blank_rationale(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("rationale must not be blank")
        return value

    @model_validator(mode="after")
    def reject_invalid_change(self) -> "SubmitProposalRequest":
        validate_proposed_change(
            self.type, self.service_name, self.proposed_change
        )
        return self


class ReviewDecision(StrEnum):
    """The maker-checker decision a reviewer records against a proposal."""

    APPROVE = "APPROVE"
    REJECT = "REJECT"


class ReviewProposalRequest(BaseModel):
    """A reviewer decision; reviewer identity is never included in the body."""

    model_config = ConfigDict(extra="forbid")

    decision: ReviewDecision
    reason: str | None = None

    @model_validator(mode="after")
    def require_reason_for_rejection(self) -> "ReviewProposalRequest":
        if self.decision == ReviewDecision.REJECT and (
            self.reason is None or not self.reason.strip()
        ):
            raise ValueError("a rejection requires a non-empty reason")
        return self


class Proposal(BaseModel):
    """An immutable submitted proposal with its independent review package."""

    model_config = ConfigDict(frozen=True)

    proposal_id: str
    type: ProposalType
    service_name: str
    proposed_change: dict[str, object]
    rationale: str
    evidence_references: list[EvidenceReference]
    source_thread_id: str
    source_message_id: str
    proposed_by: str
    baseline_fingerprint: str
    status: ProposalStatus
    created_at: datetime
    originating_excerpt: str
    evidence: list[dict[str, object]] = Field(default_factory=list)
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    review_reason: str | None = None
    applied_at: datetime | None = None
    application_error: dict[str, object] | None = None
