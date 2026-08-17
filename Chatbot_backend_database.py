import os

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
import requests

load_dotenv()


# -----------------------
# 1. LLM
# -----------------------


llm = ChatOpenAI()


# -----------------------
# 2. Tools
# -----------------------

# Tools
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=TBY2E4YOB62RHZ1E"
    r = requests.get(url)
    return r.json()


# -----------------------
# 2.1 RAG Tool
# -----------------------
# Put your source documents (.pdf or .txt) inside the RAG_DATA_DIR folder.
# On first run, an index is built from them and persisted to RAG_INDEX_DIR.
# On later runs, the saved index is loaded directly (fast, no re-embedding).
# Delete the RAG_INDEX_DIR folder any time you add/change files in RAG_DATA_DIR
# to force a rebuild.

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

RAG_DATA_DIR = "rag_data"
RAG_INDEX_DIR = "rag_index"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


def _load_documents(data_dir: str):
    docs = []
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            continue
        lower = fname.lower()
        try:
            if lower.endswith(".pdf"):
                docs.extend(PyPDFLoader(fpath).load())
            elif lower.endswith(".txt") or lower.endswith(".md"):
                docs.extend(TextLoader(fpath, encoding="utf-8").load())
            # add more elif branches here for .docx, .csv, etc. if needed
        except Exception as e:
            print(f"[RAG] Skipping {fname}: {e}")
    return docs


def _build_or_load_vectorstore():
    # 1. Reuse a saved index if it exists
    if os.path.exists(RAG_INDEX_DIR):
        try:
            return FAISS.load_local(
                RAG_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
            )
        except Exception as e:
            print(f"[RAG] Failed to load existing index, rebuilding: {e}")

    # 2. Nothing to index yet
    if not os.path.exists(RAG_DATA_DIR) or not os.listdir(RAG_DATA_DIR):
        print(f"[RAG] '{RAG_DATA_DIR}' is empty or missing — RAG tool will be inactive "
              f"until documents are added there.")
        return None

    docs = _load_documents(RAG_DATA_DIR)
    if not docs:
        print(f"[RAG] No readable .pdf/.txt/.md files found in '{RAG_DATA_DIR}'.")
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(RAG_INDEX_DIR)
    print(f"[RAG] Built index from {len(docs)} document(s) / {len(chunks)} chunk(s).")
    return vectorstore


_vectorstore = _build_or_load_vectorstore()
_retriever = _vectorstore.as_retriever(search_kwargs={"k": 4}) if _vectorstore else None


def ingest_files(file_paths: list[str]) -> str:
    """
    Ingest already-saved files (e.g. uploaded via the Streamlit frontend and
    written into RAG_DATA_DIR) into the RAG vector index. Adds to the
    existing index if one exists, otherwise creates a new one. Updates the
    live retriever immediately so rag_search reflects the new documents
    without needing an app restart.
    """
    global _vectorstore, _retriever

    docs = []
    for fpath in file_paths:
        lower = fpath.lower()
        try:
            if lower.endswith(".pdf"):
                docs.extend(PyPDFLoader(fpath).load())
            elif lower.endswith(".txt") or lower.endswith(".md"):
                docs.extend(TextLoader(fpath, encoding="utf-8").load())
            else:
                print(f"[RAG] Unsupported file type, skipping: {fpath}")
        except Exception as e:
            print(f"[RAG] Failed to load {fpath}: {e}")

    if not docs:
        return "No readable documents were found in the uploaded files."

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    if _vectorstore is None:
        _vectorstore = FAISS.from_documents(chunks, embeddings)
    else:
        _vectorstore.add_documents(chunks)

    _vectorstore.save_local(RAG_INDEX_DIR)
    _retriever = _vectorstore.as_retriever(search_kwargs={"k": 4})

    return f"Added {len(docs)} document(s) / {len(chunks)} chunk(s) to the knowledge base."


@tool
def rag_search(query: str) -> str:
    """
    Search the local knowledge base (documents placed in the 'rag_data' folder)
    and return the most relevant passages for the given query.
    Use this tool whenever the user's question could be answered from the
    project's own documents rather than general knowledge or the web.
    """
    if _retriever is None:
        return (
            "The knowledge base is empty. Add PDF or TXT files to the "
            f"'{RAG_DATA_DIR}' folder and restart the app to enable RAG search."
        )

    results = _retriever.invoke(query)
    if not results:
        return "No relevant information found in the knowledge base for this query."

    formatted = []
    for i, doc in enumerate(results, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        loc = f"{source} (page {page + 1})" if page is not None else source
        formatted.append(f"[{i}] source: {loc}\n{doc.page_content}")

    return "\n\n".join(formatted)


# Make tool list
tools = [get_stock_price, search_tool, calculator, rag_search]

# Make the LLM tool-aware
llm_with_tools = llm.bind_tools(tools)


# -----------------------
# 3. State
# -----------------------


class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]



# -----------------------
# 4. Nodes
# -----------------------

# graph nodes
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)  # Executes tool calls



# -----------------------
# 5. Checkpointer
# -----------------------

conn = sqlite3.connect(database = 'chatbot.db' , check_same_thread= False)

# Checkpointer
checkpointer = SqliteSaver(conn=conn)


# -----------------------
# 6. Graph
# -----------------------

# graph structure
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)


graph.add_edge(START, "chat_node")

# If the LLM asked for a tool, go to ToolNode; else finish
graph.add_conditional_edges("chat_node", tools_condition)

graph.add_edge("tools", "chat_node")    

chatbot = graph.compile(checkpointer=checkpointer)


# -----------------------
# 7. Helper
# -----------------------

def retrieve_all_threads():

    all_threads = set()

    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id']) # displaying all threads

    return (list(all_threads))
