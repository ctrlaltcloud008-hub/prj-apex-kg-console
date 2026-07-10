"""Durable Firestore-backed conversation store.

Implements the `ConversationStore` boundary from `chat.py` against Firestore
(or the emulator), so chat threads survive an Agent API restart. Messages
live under ``{collection}/{thread_id}/messages/{message_id}`` per the Console
design's Firestore model; Neo4j owns graph state, Firestore owns chat state.
"""

from datetime import UTC, datetime
from uuid import uuid4

from apex_kg_console.chat import CompletedAnswer


class FirestoreConversationStore:
    """Owner-private conversation messages persisted in Firestore."""

    def __init__(self, client: object, collection: str = "threads") -> None:
        self._threads = client.collection(collection)

    def _messages(self, thread_id: str) -> object:
        return self._threads.document(thread_id).collection("messages")

    def append_user(self, thread_id: str, content: str) -> str:
        message_id = str(uuid4())
        self._messages(thread_id).document(message_id).set(
            {
                "role": "user",
                "content": content,
                "created_at": datetime.now(UTC),
            }
        )
        return message_id

    def append_assistant(
        self, thread_id: str, message_id: str, answer: CompletedAnswer
    ) -> None:
        self._messages(thread_id).document(message_id).set(
            {
                "role": "assistant",
                "created_at": datetime.now(UTC),
                "completion_status": "completed",
                **answer.model_dump(mode="json"),
            }
        )

    def messages(self, thread_id: str) -> list[dict[str, object]]:
        docs = self._messages(thread_id).order_by("created_at").stream()
        return [{"id": doc.id, **doc.to_dict()} for doc in docs]

    def get_message(
        self, thread_id: str, message_id: str
    ) -> dict[str, object] | None:
        snapshot = self._messages(thread_id).document(message_id).get()
        if not snapshot.exists:
            return None
        return {"id": snapshot.id, **snapshot.to_dict()}
