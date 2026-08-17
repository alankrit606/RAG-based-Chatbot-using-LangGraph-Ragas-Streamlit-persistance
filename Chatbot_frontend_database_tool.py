import streamlit as st
from Chatbot_backend_database import chatbot, retrieve_all_threads, ingest_files, RAG_DATA_DIR
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
import os

# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get("messages", [])

# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])

# ============================ Sidebar ============================
st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("📚 Knowledge Base (RAG)")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
)

if st.sidebar.button("Add to Knowledge Base", disabled=not uploaded_files):
    os.makedirs(RAG_DATA_DIR, exist_ok=True)
    saved_paths = []

    for uf in uploaded_files:
        dest_path = os.path.join(RAG_DATA_DIR, uf.name)
        with open(dest_path, "wb") as f:
            f.write(uf.getbuffer())
        saved_paths.append(dest_path)

    with st.sidebar:
        with st.spinner("Indexing uploaded file(s)…"):
            result_msg = ingest_files(saved_paths)
        st.success(result_msg)

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages

# ============================ Main UI ============================

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])
        if message.get("sources"):
            with st.expander("📚 Sources used"):
                st.text(message["sources"])

user_input = st.chat_input("Type here")

if user_input:
    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None}
        # Collect content from any rag_search calls so we can show it as "sources"
        rag_sources = {"text": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")

                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                    # Capture RAG output specifically so we can display it as sources
                    if tool_name == "rag_search":
                        rag_sources["text"] = message_chunk.content

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

        # Show retrieved RAG passages under the answer
        if rag_sources["text"]:
            with st.expander("📚 Sources used"):
                st.text(rag_sources["text"])

    # Save assistant message (including RAG sources, if any, so they persist
    # when switching between saved conversation threads)
    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": ai_message,
            "sources": rag_sources["text"],
        }
    )