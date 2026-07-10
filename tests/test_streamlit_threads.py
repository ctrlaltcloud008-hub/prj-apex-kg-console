"""Browser-visible behavior tests for the thin Console UI."""

from datetime import UTC, datetime, timedelta

from streamlit.testing.v1 import AppTest

from apex_kg_console.models import Thread


def test_viewer_creates_thread_from_streamlit() -> None:
    class FakeAgentApi:
        def __init__(self) -> None:
            self.threads: list[Thread] = []

        def create_thread(self, title: str) -> Thread:
            now = datetime.now(UTC)
            thread = Thread(
                id="thread-1",
                owner_email="alice@example.com",
                title=title,
                created_at=now,
                updated_at=now,
                expires_at=now + timedelta(days=90),
            )
            self.threads.append(thread)
            return thread

        def list_threads(self) -> list[Thread]:
            return self.threads

        def rename_thread(self, thread_id: str, title: str) -> Thread:
            del thread_id, title
            raise AssertionError("not exercised")

        def delete_thread(self, thread_id: str) -> None:
            del thread_id
            raise AssertionError("not exercised")

    api = FakeAgentApi()

    def app_entrypoint(agent_api) -> None:
        from apex_kg_console.streamlit_app import render

        render(agent_api)

    app = AppTest.from_function(app_entrypoint, args=(api,)).run()

    app.text_input[0].set_value("Checkout investigation")
    app.button[0].click().run()

    assert [thread.title for thread in api.threads] == [
        "Checkout investigation"
    ]
    assert "Checkout investigation" in app.markdown[0].value


def _one_thread_api(now: datetime) -> object:
    class FakeAgentApi:
        def __init__(self) -> None:
            self.threads = [
                Thread(
                    id="thread-1",
                    owner_email="alice@example.com",
                    title="Initial",
                    created_at=now,
                    updated_at=now,
                    expires_at=now + timedelta(days=90),
                )
            ]

        def create_thread(self, title: str) -> Thread:
            del title
            raise AssertionError("not exercised")

        def list_threads(self) -> list[Thread]:
            return self.threads

        def get_thread(self, thread_id: str) -> Thread:
            assert thread_id == self.threads[0].id
            return self.threads[0]

        def list_messages(self, thread_id: str) -> list[dict[str, object]]:
            del thread_id
            return []

        def rename_thread(self, thread_id: str, title: str) -> Thread:
            renamed = self.threads[0].model_copy(update={"title": title})
            assert thread_id == renamed.id
            self.threads[0] = renamed
            return renamed

        def delete_thread(self, thread_id: str) -> None:
            assert thread_id == self.threads[0].id
            self.threads.clear()

    return FakeAgentApi()


def _app_for(api) -> AppTest:
    def app_entrypoint(agent_api) -> None:
        from apex_kg_console.streamlit_app import render

        render(agent_api)

    return AppTest.from_function(app_entrypoint, args=(api,))


def test_viewer_opens_thread_into_chat_view() -> None:
    api = _one_thread_api(datetime.now(UTC))
    app = _app_for(api).run()

    app.button(key="open-thread-1").click().run()

    assert app.query_params["thread_id"] == ["thread-1"]
    # The chat view shows the opened thread's title as its subheader.
    assert any("Initial" in block.value for block in app.subheader)


def test_viewer_renames_and_deletes_thread_from_list() -> None:
    api = _one_thread_api(datetime.now(UTC))
    app = _app_for(api).run()

    app.text_input(key="title-thread-1").set_value("Renamed")
    app.button(key="rename-thread-1").click().run()
    assert api.threads[0].title == "Renamed"

    app.button(key="delete-thread-1").click().run()
    assert api.threads == []
