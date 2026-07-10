"""Thread persistence boundary and implementations."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import uuid4

from apex_kg_console.models import Thread

THREAD_RETENTION = timedelta(days=90)


class ThreadRepository(Protocol):
    """Owner-scoped persistence operations used by the Agent API."""

    def create(self, owner_email: str, title: str) -> Thread:
        """Creates a thread owned by the supplied verified identity."""

    def list_for_owner(self, owner_email: str) -> list[Thread]:
        """Lists threads belonging to one owner."""

    def get_for_owner(self, thread_id: str, owner_email: str) -> Thread | None:
        """Gets a thread only when the owner matches."""

    def rename_for_owner(
        self, thread_id: str, owner_email: str, title: str
    ) -> Thread | None:
        """Renames a thread only when the owner matches."""

    def delete_for_owner(self, thread_id: str, owner_email: str) -> bool:
        """Deletes a thread only when the owner matches."""


class MemoryThreadRepository:
    """Hermetic repository for tests and local development."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or (lambda: datetime.now(UTC))
        self._threads: dict[str, Thread] = {}

    def create(self, owner_email: str, title: str) -> Thread:
        now = self._clock()
        thread = Thread(
            id=str(uuid4()),
            owner_email=owner_email,
            title=title,
            created_at=now,
            updated_at=now,
            expires_at=now + THREAD_RETENTION,
        )
        self._threads[thread.id] = thread
        return thread

    def list_for_owner(self, owner_email: str) -> list[Thread]:
        return sorted(
            (
                thread
                for thread in self._threads.values()
                if thread.owner_email == owner_email
            ),
            key=lambda thread: thread.updated_at,
            reverse=True,
        )

    def get_for_owner(self, thread_id: str, owner_email: str) -> Thread | None:
        thread = self._threads.get(thread_id)
        if thread is None or thread.owner_email != owner_email:
            return None
        return thread

    def rename_for_owner(
        self, thread_id: str, owner_email: str, title: str
    ) -> Thread | None:
        thread = self.get_for_owner(thread_id, owner_email)
        if thread is None:
            return None
        renamed = thread.model_copy(
            update={
                "title": title,
                "updated_at": self._clock(),
                "expires_at": self._clock() + THREAD_RETENTION,
            }
        )
        self._threads[thread_id] = renamed
        return renamed

    def delete_for_owner(self, thread_id: str, owner_email: str) -> bool:
        if self.get_for_owner(thread_id, owner_email) is None:
            return False
        del self._threads[thread_id]
        return True


class FirestoreThreadRepository:
    """Firestore-backed owner-scoped thread repository."""

    def __init__(self, client: object, collection: str = "threads") -> None:
        self._collection = client.collection(collection)

    def create(self, owner_email: str, title: str) -> Thread:
        now = datetime.now(UTC)
        document = self._collection.document()
        thread = Thread(
            id=document.id,
            owner_email=owner_email,
            title=title,
            created_at=now,
            updated_at=now,
            expires_at=now + THREAD_RETENTION,
        )
        document.set(thread.model_dump(exclude={"id"}))
        return thread

    def list_for_owner(self, owner_email: str) -> list[Thread]:
        query = self._collection.where("owner_email", "==", owner_email)
        return sorted(
            (Thread(id=item.id, **item.to_dict()) for item in query.stream()),
            key=lambda thread: thread.updated_at,
            reverse=True,
        )

    def get_for_owner(self, thread_id: str, owner_email: str) -> Thread | None:
        snapshot = self._collection.document(thread_id).get()
        if not snapshot.exists:
            return None
        thread = Thread(id=snapshot.id, **snapshot.to_dict())
        return thread if thread.owner_email == owner_email else None

    def rename_for_owner(
        self, thread_id: str, owner_email: str, title: str
    ) -> Thread | None:
        thread = self.get_for_owner(thread_id, owner_email)
        if thread is None:
            return None
        now = datetime.now(UTC)
        expires_at = now + THREAD_RETENTION
        self._collection.document(thread_id).update(
            {"title": title, "updated_at": now, "expires_at": expires_at}
        )
        return thread.model_copy(
            update={"title": title, "updated_at": now, "expires_at": expires_at}
        )

    def delete_for_owner(self, thread_id: str, owner_email: str) -> bool:
        if self.get_for_owner(thread_id, owner_email) is None:
            return False
        self._collection.document(thread_id).delete()
        return True
