"""Conversation and document controls for Adaptive RAG."""

from pathlib import Path

import streamlit as st

from streamlit_app.utils.api_client import (
    LOCAL_MODE,
    ChatRequestError,
    document_upload_rag,
    query_backend,
)

st.set_page_config(page_title="Adaptive RAG", page_icon=":material/description:", layout="wide")
st.html(Path(__file__).resolve().parents[1] / "workspace.css")

session_key = "session_id" if LOCAL_MODE else "jwt_token"
if session_key not in st.session_state:
    st.switch_page("home.py")

history = st.session_state.setdefault("chat_history", [])
action = "New conversation" if LOCAL_MODE else "Sign out"
with st.sidebar:
    st.html("""
        <div class="brand"><span class="brand-mark" aria-hidden="true">AR</span> Adaptive RAG</div>
    """)
    if st.button(action, icon=":material/add:" if LOCAL_MODE else ":material/logout:", width="stretch"):
        st.session_state["confirm_reset"] = True
    if st.session_state.get("confirm_reset"):
        st.caption("Start a fresh chat?" if LOCAL_MODE else "Sign out of this session?")
        if st.button("Confirm", type="primary", width="stretch"):
            st.session_state.clear()
            st.switch_page("home.py")
        if st.button("Cancel", width="stretch"):
            st.session_state["confirm_reset"] = False
            st.rerun()

    st.divider()
    st.header("Document")
    st.caption("Upload one PDF or TXT file. A new upload replaces the searchable document.")
    with st.form("document_upload"):
        file = st.file_uploader("Choose a PDF or TXT file", type=("pdf", "txt"))
        description = st.text_input(
            "Document description",
            placeholder="Employee travel and expense policy",
            max_chars=300,
        )
        upload = st.form_submit_button(
            "Index document", type="primary", icon=":material/upload:", width="stretch"
        )
    if upload:
        if file is None or not description.strip():
            st.warning("Choose a file and add a short description.")
        else:
            with st.spinner("Indexing document…"):
                if document_upload_rag(file, description.strip()):
                    st.session_state["last_upload"] = file.name
                    st.success("Document indexed.")
                else:
                    st.error("Indexing failed. Check the file and try again.")
    if last_upload := st.session_state.get("last_upload"):
        st.caption(f"Last upload in this session: {last_upload}")

st.html("""
    <div class="masthead">
        <div class="brand"><span class="brand-mark" aria-hidden="true">AR</span> Adaptive RAG</div>
        <nav class="masthead-links" aria-label="Project tools">
            <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noopener">API docs</a>
            <a href="http://127.0.0.1:8502/" target="_blank" rel="noopener">rag-probe</a>
        </nav>
    </div>
    <header class="page-intro">
        <h1>Conversation</h1>
        <p>Ask about an uploaded document, explore a topic, or look up current information.</p>
    </header>
""")

starter_question = None
if not history:
    with st.container(key="chat_starters"):
        st.caption("Try a question")
        starters = (
            ("Explain retrieval-augmented generation", "What is retrieval-augmented generation? Give a practical example.", "school"),
            ("Look up the latest Python release", "What is the latest stable Python release listed on python.org?", "public"),
        )
        for index, (label, question, icon) in enumerate(starters):
            if st.button(label, key=f"starter_{index}", icon=f":material/{icon}:", width="stretch"):
                starter_question = question

for role, message in history:
    if role == "error":
        st.error(message)
    else:
        avatar = ":material/person:" if role == "user" else ":material/description:"
        with st.chat_message(role, avatar=avatar):
            st.markdown(message)

question = st.chat_input("Ask a question…", max_chars=4000) or starter_question
if question and question.strip():
    question = question.strip()
    history.append(("user", question))
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    try:
        with st.chat_message("assistant", avatar=":material/description:"):
            with st.spinner("Adaptive RAG is answering…"):
                answer = query_backend(question, st.session_state[session_key])
            history.append(("assistant", answer))
    except ChatRequestError as error:
        history.append(("error", str(error)))
    st.rerun()
