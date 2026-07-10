"""Bounded grounded topology chat and SSE event contract."""

import json
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from apex_kg_console.models import ProposalDraft

APPROVED_TOOLS = frozenset(
    {
        "get_service_subgraph",
        "find_dependency_path",
        "get_services_touching_topic",
        "get_shared_infrastructure",
        "get_architecture_overview",
        "get_landscape",
    }
)


class ToolCall(BaseModel):
    """A requested invocation of one approved typed read tool."""

    model_config = ConfigDict(extra="forbid")

    name: Literal[
        "get_service_subgraph",
        "find_dependency_path",
        "get_services_touching_topic",
        "get_shared_infrastructure",
        "get_architecture_overview",
        "get_landscape",
    ]
    arguments: dict[str, object]


class ModelTurn(BaseModel):
    """Schema-constrained output returned by the language model."""

    model_config = ConfigDict(extra="forbid")

    tool_calls: list[ToolCall] = Field(default_factory=list)
    answer: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    limitation: str | None = None
    proposal: ProposalDraft | None = None


class Evidence(BaseModel):
    """Current-turn evidence exposed with a grounded answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    tool: str
    parameters: dict[str, object]
    collected_at: datetime
    freshness: str
    facts: list[str]
    state: Literal["success", "unavailable"]
    error_code: str | None = None


class CompletedAnswer(BaseModel):
    """Validated durable assistant response."""

    text: str
    evidence: list[Evidence]
    evidence_ids: list[str]
    limitation: str | None = None
    proposal_draft: ProposalDraft | None = None


class Model(Protocol):
    """Vertex model boundary used by the bounded agent."""

    def respond(
        self,
        question: str,
        evidence: list[Evidence],
        allowed_tools: frozenset[str],
    ) -> ModelTurn | Mapping[str, object]:
        """Returns the next schema-constrained agent turn."""


class ReadTools(Protocol):
    """Typed MCP read boundary exposed to the agent."""

    def call(
        self, name: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        """Invokes one approved MCP read operation."""


class ConversationStore(Protocol):
    """Durability boundary for owner-private conversation messages."""

    def append_user(self, thread_id: str, content: str) -> str:
        """Appends a user message before inference and returns its id."""

    def append_assistant(
        self, thread_id: str, message_id: str, answer: CompletedAnswer
    ) -> None:
        """Durably appends only a validated completed answer under an id."""

    def messages(self, thread_id: str) -> list[dict[str, object]]:
        """Returns durable messages for reopening a thread."""

    def get_message(
        self, thread_id: str, message_id: str
    ) -> dict[str, object] | None:
        """Returns one durable message by id, or None when absent."""


class MemoryConversationStore:
    """Hermetic conversation store for local use and behavior tests."""

    def __init__(self) -> None:
        self._messages: dict[str, list[dict[str, object]]] = {}

    def append_user(self, thread_id: str, content: str) -> str:
        message_id = str(uuid4())
        self._messages.setdefault(thread_id, []).append(
            {"id": message_id, "role": "user", "content": content}
        )
        return message_id

    def append_assistant(
        self, thread_id: str, message_id: str, answer: CompletedAnswer
    ) -> None:
        self._messages.setdefault(thread_id, []).append(
            {
                "id": message_id,
                "role": "assistant",
                **answer.model_dump(mode="json"),
            }
        )

    def messages(self, thread_id: str) -> list[dict[str, object]]:
        return list(self._messages.get(thread_id, []))

    def get_message(
        self, thread_id: str, message_id: str
    ) -> dict[str, object] | None:
        for message in self._messages.get(thread_id, []):
            if message.get("id") == message_id:
                return dict(message)
        return None


class TopologyChat:
    """Runs a bounded tool loop and emits documented server-sent events."""

    def __init__(
        self,
        model: Model,
        tools: ReadTools,
        store: ConversationStore,
        *,
        max_tool_calls: int = 4,
        tool_timeout_seconds: float = 10.0,
        max_model_attempts: int = 2,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._model = model
        self._tools = tools
        self._store = store
        self._max_tool_calls = max_tool_calls
        self._tool_timeout_seconds = tool_timeout_seconds
        self._max_model_attempts = max_model_attempts
        self._clock = clock or (lambda: datetime.now(UTC))

    def begin(self, thread_id: str, question: str) -> Iterable[str]:
        """Persists the question and returns its SSE response stream."""
        self._store.append_user(thread_id, question)
        return self._stream(thread_id, question)

    def messages(self, thread_id: str) -> list[dict[str, object]]:
        """Returns durable messages visible when a thread is reopened."""
        return self._store.messages(thread_id)

    def _stream(self, thread_id: str, question: str) -> Iterable[str]:
        response_id = str(uuid4())
        yield _sse("response.started", {"response_id": response_id})
        evidence: list[Evidence] = []
        tool_calls = 0
        while True:
            try:
                turn = self._model_turn(question, evidence)
            except ValueError as error:
                yield _sse(
                    "response.error",
                    {"code": str(error), "retryable": False},
                )
                return
            except Exception:
                yield _sse(
                    "response.error",
                    {"code": "model_unavailable", "retryable": True},
                )
                return
            if turn.tool_calls:
                for call in turn.tool_calls:
                    if tool_calls >= self._max_tool_calls:
                        yield _sse(
                            "response.error",
                            {
                                "code": "tool_budget_exceeded",
                                "retryable": False,
                            },
                        )
                        return
                    tool_calls += 1
                    yield _sse(
                        "tool.started",
                        {"tool": call.name, "parameters": call.arguments},
                    )
                    item = self._invoke_tool(call)
                    evidence.append(item)
                    yield _sse("tool.completed", {"tool": call.name})
                    yield _sse(
                        "evidence.available", item.model_dump(mode="json")
                    )
                continue
            try:
                answer = self._validate_answer(turn, evidence)
            except ValueError as error:
                yield _sse(
                    "response.error",
                    {"code": str(error), "retryable": False},
                )
                return
            yield _sse("response.delta", {"text": answer.text})
            if answer.proposal_draft is not None:
                yield _sse(
                    "proposal.draft",
                    answer.proposal_draft.model_dump(mode="json"),
                )
            self._store.append_assistant(thread_id, response_id, answer)
            yield _sse(
                "response.completed",
                {"response_id": response_id, **answer.model_dump(mode="json")},
            )
            return

    def _model_turn(self, question: str, evidence: list[Evidence]) -> ModelTurn:
        last_error: ValidationError | None = None
        for _ in range(self._max_model_attempts):
            raw = self._model.respond(question, evidence, APPROVED_TOOLS)
            try:
                return ModelTurn.model_validate(raw)
            except ValidationError as error:
                last_error = error
        raise ValueError("invalid_model_output") from last_error

    def _invoke_tool(self, call: ToolCall) -> Evidence:
        try:
            arguments = _validate_arguments(call)
        except ValidationError:
            return self._unavailable(call, "invalid_tool_arguments")
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self._tools.call, call.name, arguments)
        try:
            raw = future.result(timeout=self._tool_timeout_seconds)
            result = ToolResult.model_validate(raw)
            return Evidence(
                id=str(uuid4()),
                tool=call.name,
                parameters=dict(arguments),
                collected_at=self._clock(),
                freshness=result.freshness,
                facts=result.facts,
                state="success",
            )
        except TimeoutError:
            future.cancel()
            return self._unavailable(call, "tool_timeout")
        except Exception:
            return self._unavailable(call, "tool_unavailable")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _unavailable(self, call: ToolCall, code: str) -> Evidence:
        return Evidence(
            id=str(uuid4()),
            tool=call.name,
            parameters=call.arguments,
            collected_at=self._clock(),
            freshness="unavailable",
            facts=[],
            state="unavailable",
            error_code=code,
        )

    @staticmethod
    def _validate_answer(
        turn: ModelTurn, evidence: list[Evidence]
    ) -> CompletedAnswer:
        if turn.answer is None:
            raise ValueError("invalid_model_output")
        successful_ids = {
            item.id for item in evidence if item.state == "success"
        }
        if turn.limitation is None and (
            not turn.evidence_ids
            or not set(turn.evidence_ids).issubset(successful_ids)
        ):
            raise ValueError("ungrounded_answer")
        if turn.proposal is not None and (
            not turn.proposal.evidence_ids
            or not set(turn.proposal.evidence_ids).issubset(successful_ids)
        ):
            raise ValueError("ungrounded_draft")
        return CompletedAnswer(
            text=turn.answer,
            evidence=evidence,
            evidence_ids=turn.evidence_ids,
            limitation=turn.limitation,
            proposal_draft=turn.proposal,
        )


class ToolResult(BaseModel):
    """Validated response accepted from a typed MCP read operation."""

    model_config = ConfigDict(extra="forbid")

    freshness: str
    facts: list[str]


class ServiceSubgraphArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_name: str = Field(min_length=1)


class DependencyPathArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    from_service: str = Field(min_length=1)
    to_service: str = Field(min_length=1)


class TopicArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(min_length=1)


class SharedInfrastructureArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_names: list[str] = Field(min_length=2)
    min_services: int = Field(default=2, ge=2)


class NoArguments(BaseModel):
    """Argument model for the whole-graph read tools, which take no input."""

    model_config = ConfigDict(extra="forbid")


_ARGUMENT_MODELS = {
    "get_service_subgraph": ServiceSubgraphArguments,
    "find_dependency_path": DependencyPathArguments,
    "get_services_touching_topic": TopicArguments,
    "get_shared_infrastructure": SharedInfrastructureArguments,
    "get_architecture_overview": NoArguments,
    "get_landscape": NoArguments,
}


def _validate_arguments(call: ToolCall) -> dict[str, object]:
    model = _ARGUMENT_MODELS[call.name]
    return model.model_validate(call.arguments).model_dump()


def _sse(event: str, data: Mapping[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
