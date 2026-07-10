"""Private FastAPI Agent API entry point."""

from datetime import datetime
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Response,
    status,
)
from google.cloud import firestore
from starlette.responses import StreamingResponse

from apex_kg_console.auth import (
    Authenticator,
    GoogleCloudIdentityMemberships,
    GoogleIapVerifier,
    RoleGroups,
    RoleResolver,
    StaticGroupMemberships,
)
from apex_kg_console.chat import (
    MemoryConversationStore,
    ModelTurn,
    TopologyChat,
)
from apex_kg_console.models import (
    Actor,
    CreateResponseRequest,
    CreateThreadRequest,
    Proposal,
    ProposalStatus,
    ProposalType,
    RenameThreadRequest,
    ReviewProposalRequest,
    SubmitProposalRequest,
    Thread,
)
from apex_kg_console.proposals import (
    EventPublisher,
    GatewayUnavailableError,
    InvalidProposalStateError,
    MemoryEventPublisher,
    MemoryProposalGateway,
    NotAuthorizedError,
    ProposalGateway,
    ProposalNotFoundError,
    ProposalService,
    SelfApprovalError,
    SourceNotFoundError,
)
from apex_kg_console.settings import Settings
from apex_kg_console.threads import (
    FirestoreThreadRepository,
    MemoryThreadRepository,
    ThreadRepository,
)


def create_app(
    *,
    settings: Settings,
    repository: ThreadRepository,
    authenticator: Authenticator,
    topology_chat: TopologyChat | None = None,
    proposal_service: ProposalService | None = None,
) -> FastAPI:
    """Builds the API with explicit external-boundary dependencies."""
    app = FastAPI(title="Apex KG Console Agent API")

    actor_dependency = Annotated[Actor, Depends(authenticator.actor_for)]

    @app.post("/v1/threads", response_model=Thread, status_code=201)
    def create_thread(
        request: CreateThreadRequest,
        actor: actor_dependency,
    ) -> Thread:
        return repository.create(actor.email, request.title)

    @app.get("/v1/threads", response_model=list[Thread])
    def list_threads(actor: actor_dependency) -> list[Thread]:
        return repository.list_for_owner(actor.email)

    @app.get("/v1/threads/{thread_id}", response_model=Thread)
    def get_thread(thread_id: str, actor: actor_dependency) -> Thread:
        thread = repository.get_for_owner(thread_id, actor.email)
        if thread is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
        return thread

    @app.patch("/v1/threads/{thread_id}", response_model=Thread)
    def rename_thread(
        thread_id: str,
        request: RenameThreadRequest,
        actor: actor_dependency,
    ) -> Thread:
        thread = repository.rename_for_owner(
            thread_id, actor.email, request.title
        )
        if thread is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
        return thread

    @app.delete("/v1/threads/{thread_id}", status_code=204)
    def delete_thread(thread_id: str, actor: actor_dependency) -> Response:
        if not repository.delete_for_owner(thread_id, actor.email):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
        return Response(status_code=204)

    if topology_chat is not None:

        @app.post("/v1/threads/{thread_id}/messages")
        def create_response(
            thread_id: str,
            request: CreateResponseRequest,
            actor: actor_dependency,
        ) -> StreamingResponse:
            if repository.get_for_owner(thread_id, actor.email) is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
            try:
                stream = topology_chat.begin(thread_id, request.message)
            except Exception as error:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Conversation persistence is unavailable",
                ) from error
            return StreamingResponse(stream, media_type="text/event-stream")

        @app.get("/v1/threads/{thread_id}/messages")
        def list_messages(
            thread_id: str, actor: actor_dependency
        ) -> list[dict[str, object]]:
            if repository.get_for_owner(thread_id, actor.email) is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
            return topology_chat.messages(thread_id)

    if proposal_service is not None:

        @app.post("/v1/proposals", response_model=Proposal, status_code=201)
        def submit_proposal(
            request: SubmitProposalRequest,
            actor: actor_dependency,
        ) -> Proposal:
            try:
                return proposal_service.submit(actor, request)
            except NotAuthorizedError as error:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Proposer capability is required",
                ) from error
            except SourceNotFoundError as error:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND
                ) from error
            except GatewayUnavailableError as error:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Proposal storage is unavailable",
                ) from error

        @app.get("/v1/proposals", response_model=list[Proposal])
        def list_proposals(
            actor: actor_dependency,
            status_filter: Annotated[
                ProposalStatus | None, Query(alias="status")
            ] = None,
            service_name: str | None = None,
            proposal_type: Annotated[
                ProposalType | None, Query(alias="type")
            ] = None,
            proposed_by: str | None = None,
            created_after: datetime | None = None,
            created_before: datetime | None = None,
        ) -> list[Proposal]:
            try:
                return proposal_service.list(
                    actor,
                    status=status_filter,
                    service_name=service_name,
                    proposal_type=proposal_type,
                    proposed_by=proposed_by,
                    created_after=created_after,
                    created_before=created_before,
                )
            except NotAuthorizedError as error:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Reviewer capability is required",
                ) from error

        @app.get("/v1/proposals/{proposal_id}", response_model=Proposal)
        def get_proposal(proposal_id: str, actor: actor_dependency) -> Proposal:
            proposal = proposal_service.get(proposal_id)
            if proposal is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
            return proposal

        @app.post("/v1/proposals/{proposal_id}/review", response_model=Proposal)
        def review_proposal(
            proposal_id: str,
            request: ReviewProposalRequest,
            actor: actor_dependency,
        ) -> Proposal:
            try:
                return proposal_service.review(actor, proposal_id, request)
            except (NotAuthorizedError, SelfApprovalError) as error:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=str(error),
                ) from error
            except ProposalNotFoundError as error:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND
                ) from error
            except InvalidProposalStateError as error:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(error),
                ) from error
            except GatewayUnavailableError as error:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Proposal review is unavailable",
                ) from error

        @app.post(
            "/v1/proposals/{proposal_id}/retry-application",
            response_model=Proposal,
        )
        def retry_application(
            proposal_id: str, actor: actor_dependency
        ) -> Proposal:
            try:
                return proposal_service.retry_application(actor, proposal_id)
            except NotAuthorizedError as error:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=str(error),
                ) from error
            except ProposalNotFoundError as error:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND
                ) from error
            except InvalidProposalStateError as error:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(error),
                ) from error
            except GatewayUnavailableError as error:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Proposal retry is unavailable",
                ) from error

    return app


def create_test_app(
    model: object | None = None,
    tools: object | None = None,
    *,
    groups: list[str] | None = None,
    gateway: ProposalGateway | None = None,
    publisher: EventPublisher | None = None,
) -> FastAPI:
    """Builds a hermetic local app through the same public HTTP surface."""
    role_groups = RoleGroups("viewers", "proposers", "reviewers")
    authenticator = Authenticator(
        environment="local",
        mock_auth=True,
        audience="",
        verifier=GoogleIapVerifier(),
        roles=RoleResolver(
            StaticGroupMemberships(groups or ["viewers"]), role_groups
        ),
    )

    class LimitationModel:
        def respond(self, question, evidence, allowed_tools):
            del question, evidence, allowed_tools
            return ModelTurn(
                answer="This question is outside the available topology tools.",
                limitation="No approved read tool can answer this question.",
            )

    class NoTools:
        def call(self, name, arguments):
            del name, arguments
            raise RuntimeError("No tools configured")

    store = MemoryConversationStore()
    repository = MemoryThreadRepository()
    topology_chat = TopologyChat(
        model or LimitationModel(),
        tools or NoTools(),
        store,
    )
    proposal_service = ProposalService(
        gateway=gateway or MemoryProposalGateway(),
        publisher=publisher or MemoryEventPublisher(),
        threads=repository,
        conversations=store,
    )
    return create_app(
        settings=Settings(env="local", mock_auth=True),
        repository=repository,
        authenticator=authenticator,
        topology_chat=topology_chat,
        proposal_service=proposal_service,
    )


def _build_model() -> object:
    """Selects the chat reasoning model from ``MODEL_PROVIDER``.

    ``vertex`` (default) uses Gemini on Vertex AI via Application Default
    Credentials; ``anthropic`` uses Claude via the Anthropic API. The import
    is lazy so only the chosen provider's SDK is required at runtime.
    """
    import os

    provider = os.environ.get("MODEL_PROVIDER", "vertex").lower()
    if provider == "anthropic":
        from apex_kg_console.claude_model import ClaudeModel

        return ClaudeModel()
    if provider == "vertex":
        from apex_kg_console.vertex_model import VertexModel

        return VertexModel()
    raise ValueError(
        f"unknown MODEL_PROVIDER '{provider}'; use 'vertex' or 'anthropic'"
    )


def local_app() -> FastAPI:
    """Builds a runnable local app wired to Claude and the live MCP.

    Mock IAP identity (``X-Test-Identity``), a Firestore-backed thread store
    (point ``FIRESTORE_EMULATOR_HOST`` at the emulator), a reasoning model
    (``MODEL_PROVIDER`` selects ``vertex`` (default) or ``anthropic``), and
    the service-graph MCP read tools against live Neo4j. Enabled only under
    ``ENV=local``; it never runs in production.
    """
    import os

    from apex_kg_console.conversations import FirestoreConversationStore
    from apex_kg_console.mcp_tools import McpReadTools

    settings = Settings(env="local", mock_auth=True)
    role_groups = RoleGroups("viewers", "proposers", "reviewers")
    authenticator = Authenticator(
        environment="local",
        mock_auth=True,
        audience="",
        verifier=GoogleIapVerifier(),
        roles=RoleResolver(
            StaticGroupMemberships(["viewers", "proposers", "reviewers"]),
            role_groups,
        ),
    )
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "apex-local")
    client = firestore.Client(project=project)
    repository = FirestoreThreadRepository(
        client, settings.firestore_collection
    )
    store = FirestoreConversationStore(client, settings.firestore_collection)
    mcp_endpoint = os.environ.get("MCP_ENDPOINT", "http://localhost:8090/mcp")
    topology_chat = TopologyChat(
        _build_model(),
        McpReadTools(mcp_endpoint),
        store,
    )
    proposal_service = ProposalService(
        gateway=MemoryProposalGateway(),
        publisher=MemoryEventPublisher(),
        threads=repository,
        conversations=store,
    )
    return create_app(
        settings=settings,
        repository=repository,
        authenticator=authenticator,
        topology_chat=topology_chat,
        proposal_service=proposal_service,
    )


def production_app(settings: Settings | None = None) -> FastAPI:
    """Builds a production app using Google authentication and Firestore."""
    settings = settings or Settings()
    groups = RoleGroups(
        settings.viewer_group,
        settings.proposer_group,
        settings.reviewer_group,
    )
    authenticator = Authenticator(
        environment=settings.env,
        mock_auth=settings.mock_auth,
        audience=settings.iap_audience,
        verifier=GoogleIapVerifier(),
        roles=RoleResolver(GoogleCloudIdentityMemberships(), groups),
    )
    repository = FirestoreThreadRepository(
        firestore.Client(), settings.firestore_collection
    )
    return create_app(
        settings=settings,
        repository=repository,
        authenticator=authenticator,
    )
