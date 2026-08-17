LangGraph RAG Chatbot

A conversational AI chatbot built with LangGraph and Streamlit, featuring tool-calling (web search, calculator, stock prices), a RAG (Retrieval-Augmented Generation) knowledge base built on FAISS, persistent multi-thread chat history via SQLite, and a RAGAS-based evaluation pipeline for measuring retrieval/answer quality.

✨ Features
Multi-turn conversational agent powered by LangGraph's StateGraph, with tool-calling routed automatically via tools_condition.
Tool integrations:
🔍 Web search (DuckDuckGo)
🧮 Calculator (add / sub / mul / div)
📈 Stock price lookup (Alpha Vantage)
📚 RAG search over your own documents
Retrieval-Augmented Generation (RAG):
Upload PDF / TXT / MD files directly from the Streamlit sidebar.
Documents are chunked, embedded (OpenAI text-embedding-3-small), and indexed with FAISS.
Index persists to disk and incrementally updates as new files are added — no restart required.
Persistent chat history: conversations are checkpointed to a local SQLite database (chatbot.db), so you can revisit past threads from the sidebar.
Source transparency: retrieved RAG passages are shown to the user in an expandable "Sources used" panel.
Automated evaluation: eval_rag.py uses RAGAS to score the RAG pipeline on faithfulness, answer relevancy, context precision, and context recall.
🏗️ Project Structure
.
├── Chatbot_backend_database.py        # LangGraph agent, tools, RAG index, SQLite checkpointer
├── Chatbot_frontend_database_tool.py  # Streamlit UI (chat + file upload + thread history)
├── eval_rag.py                        # RAGAS evaluation script for the RAG tool
├── rag_data/                          # (created at runtime) your source documents
├── rag_index/                         # (created at runtime) persisted FAISS index
└── chatbot.db                         # (created at runtime) SQLite checkpoint store
⚙️ Requirements
Python 3.10+
An OpenAI API key
An Alpha Vantage API key (for stock price lookups)
Install dependencies
bash
pip install langgraph langchain-core langchain-openai langchain-community \
            langchain-text-splitters faiss-cpu streamlit python-dotenv \
            duckduckgo-search requests pandas datasets ragas

💡 Consider pinning these in a requirements.txt for reproducible installs.

🔑 Environment Variables

Create a .env file in the project root:

env
OPENAI_API_KEY=your_openai_api_key_here

⚠️ Security note: the Alpha Vantage API key is currently hardcoded directly in Chatbot_backend_database.py (get_stock_price). Before pushing this repo publicly, move it into .env (e.g. ALPHAVANTAGE_API_KEY) and load it with os.getenv(...), otherwise your key will be exposed in version control.

🚀 Running the App
Clone the repo and install dependencies (see above).
Add your .env file with the required keys.
(Optional) Place PDF/TXT/MD files in a rag_data/ folder to pre-build a knowledge base before first launch.
Start the Streamlit app:
bash
streamlit run Chatbot_frontend_database_tool.py
Open the local URL Streamlit prints (usually http://localhost:8501).
Using the app
New Chat — starts a fresh conversation thread.
Knowledge Base (RAG) — upload PDF/TXT/MD files and click "Add to Knowledge Base" to index them live; the agent can then use rag_search to answer questions from your documents.
My Conversations — switch between previously saved chat threads (persisted in chatbot.db).
Ask questions normally — the agent decides whether to answer directly or call a tool (web search, calculator, stock price, or RAG search).
📊 Evaluating the RAG Pipeline

eval_rag.py scores your RAG tool using RAGAS metrics: faithfulness, answer relevancy, context precision, and context recall.

Make sure rag_data/ has documents and the FAISS index exists (run the app once, or call ingest_files()).
Edit GOLDEN_DATASET in eval_rag.py with real question/answer pairs drawn from your documents (10–20 pairs recommended for meaningful results).
Run:
bash
python eval_rag.py
Results are printed per-question and as overall averages, and saved to rag_eval_results.csv.
🧩 How It Works (Architecture)
User Input (Streamlit)
        │
        ▼
  LangGraph StateGraph
        │
   ┌────┴────┐
   │chat_node│──(needs tool?)──► ToolNode ─► back to chat_node
   └────┬────┘
        │ (no tool needed)
        ▼
   Final Answer + Sources
        │
        ▼
  SQLite Checkpointer (chatbot.db)
chat_node invokes the LLM (bound with tools) on the running message history.
tools_condition routes to the ToolNode if the LLM requested a tool call, otherwise ends the turn.
SqliteSaver checkpoints state after every step, enabling persistent, resumable multi-thread conversations.
📝 Notes / Possible Improvements
Move the hardcoded Alpha Vantage key into environment variables.
Add a requirements.txt / pyproject.toml for dependency pinning.
Add support for more document types (.docx, .csv) in _load_documents / ingest_files.
Add authentication if deploying publicly, since anyone can upload files into the knowledge base.
📄 License

Add your preferred license here (e.g. MIT).
