"""Thin Streamlit thread + chat interface for the Apex KG Console."""

import os

import streamlit as st

from apex_kg_console.console_client import AgentApiClient


def render(client: AgentApiClient) -> None:
    """Renders the owner-thread workflow through the Agent API only."""
    st.set_page_config(page_title="Apex KG Console", layout="wide")
    st.title("Apex KG Console")

    open_thread_id = st.query_params.get("thread_id")
    if open_thread_id:
        _render_chat(client, open_thread_id)
        return

    with st.form("create-thread", clear_on_submit=True):
        title = st.text_input("New investigation title")
        if st.form_submit_button("Create") and title.strip():
            client.create_thread(title.strip())
            st.rerun()

    for thread in client.list_threads():
        with st.container(border=True):
            st.markdown(f"### 💬 {thread.title}")
            if st.button("Open", key=f"open-{thread.id}"):
                st.query_params["thread_id"] = thread.id
                st.rerun()
            renamed = st.text_input(
                "Title", value=thread.title, key=f"title-{thread.id}"
            )
            left, right = st.columns(2)
            if left.button("Rename", key=f"rename-{thread.id}"):
                client.rename_thread(thread.id, renamed)
                st.rerun()
            if right.button("Delete", key=f"delete-{thread.id}"):
                client.delete_thread(thread.id)
                st.rerun()


def _render_chat(client: AgentApiClient, thread_id: str) -> None:
    """Renders one thread's grounded topology conversation."""
    thread = client.get_thread(thread_id)
    st.subheader(f"💬 {thread.title}")
    if st.button("← Back to threads"):
        st.query_params.clear()
        st.rerun()

    for message in client.list_messages(thread_id):
        role = message.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(message.get("content") or message.get("text") or "")
            _render_evidence(message.get("evidence") or [])

    question = st.chat_input("Ask about the service graph…")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_box = st.empty()
        status = st.status("Thinking…", expanded=False)
        evidence: list[dict] = []
        answer = ""
        for event, data in client.send_message(thread_id, question):
            if event == "tool.started":
                status.update(label=f"Calling {data.get('tool')}…")
            elif event == "evidence.available":
                evidence.append(data)
            elif event == "response.delta":
                answer = str(data.get("text", ""))
                answer_box.markdown(answer)
            elif event == "response.completed":
                answer = str(data.get("text", answer))
                answer_box.markdown(answer)
                limitation = data.get("limitation")
                if limitation:
                    st.info(f"Limitation: {limitation}")
                status.update(label="Done", state="complete")
            elif event == "response.error":
                status.update(label="Error", state="error")
                st.error(_friendly_error(data))
        _render_evidence(evidence)


_ERROR_MESSAGES = {
    "model_unavailable": "The assistant is momentarily unavailable. This is "
    "usually transient — ask your question again.",
    "invalid_model_output": "The assistant returned a malformed reply. Please "
    "rephrase and try again.",
    "ungrounded_answer": "The assistant could not ground an answer in the "
    "graph. Try naming a specific service, topic, or pair of services.",
    "tool_budget_exceeded": "That question needed too many graph lookups. Try "
    "narrowing it to a specific service or topic.",
}


def _friendly_error(data: dict) -> str:
    """Turns an error event into a human-readable, actionable message."""
    code = str(data.get("code", "unknown"))
    message = _ERROR_MESSAGES.get(code, f"Something went wrong ({code}).")
    if data.get("retryable"):
        message += " (You can safely retry.)"
    return message


def _render_evidence(evidence: list) -> None:
    """Renders expandable evidence cards for a grounded answer."""
    for item in evidence:
        label = f"🔎 {item.get('tool')} — {item.get('state')}"
        with st.expander(label):
            st.caption(
                f"params: {item.get('parameters')} · "
                f"freshness: {item.get('freshness')}"
            )
            if item.get("state") == "success":
                for fact in item.get("facts", []):
                    st.code(fact)
            else:
                st.warning(f"unavailable: {item.get('error_code')}")


def main() -> None:
    """Runs the configured Streamlit application."""
    identity = os.environ.get("TEST_IDENTITY", "engineer@apex.local")
    client = AgentApiClient(
        os.environ["AGENT_API_URL"],
        headers={"X-Test-Identity": identity},
    )
    render(client)


if __name__ == "__main__":
    main()
