"""Contract tests for Firestore thread persistence."""

from typing import Any

from apex_kg_console.threads import FirestoreThreadRepository


def test_firestore_adapter_persists_owner_scoped_ttl_documents() -> None:
    class Snapshot:
        def __init__(
            self, document_id: str, data: dict[str, Any] | None
        ) -> None:
            self.id = document_id
            self.exists = data is not None
            self._data = data

        def to_dict(self) -> dict[str, Any]:
            return dict(self._data or {})

    class Document:
        def __init__(self, collection: "Collection", document_id: str) -> None:
            self.id = document_id
            self._collection = collection

        def set(self, data: dict[str, Any]) -> None:
            self._collection.documents[self.id] = data

        def get(self) -> Snapshot:
            return Snapshot(self.id, self._collection.documents.get(self.id))

        def update(self, data: dict[str, Any]) -> None:
            self._collection.documents[self.id].update(data)

        def delete(self) -> None:
            del self._collection.documents[self.id]

    class Query:
        def __init__(self, collection: "Collection", owner: str) -> None:
            self._collection = collection
            self._owner = owner

        def stream(self) -> list[Snapshot]:
            return [
                Snapshot(document_id, data)
                for document_id, data in self._collection.documents.items()
                if data["owner_email"] == self._owner
            ]

    class Collection:
        def __init__(self) -> None:
            self.documents: dict[str, dict[str, Any]] = {}

        def document(self, document_id: str = "thread-1") -> Document:
            return Document(self, document_id)

        def where(self, field: str, operator: str, value: str) -> Query:
            assert (field, operator) == ("owner_email", "==")
            return Query(self, value)

    class Firestore:
        def __init__(self) -> None:
            self.threads = Collection()

        def collection(self, name: str) -> Collection:
            assert name == "threads"
            return self.threads

    firestore = Firestore()
    repository = FirestoreThreadRepository(firestore)

    created = repository.create("alice@example.com", "Investigation")

    assert repository.list_for_owner("alice@example.com") == [created]
    assert repository.list_for_owner("bob@example.com") == []
    persisted = firestore.threads.documents[created.id]
    assert persisted["expires_at"] > persisted["updated_at"]
