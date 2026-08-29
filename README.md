# 🤖 LangGraph RAG Chatbot

A conversational AI chatbot built with **LangGraph** and **Streamlit**, featuring:

* 🧠 Tool-calling
* 🔍 Web search
* 🧮 Calculator
* 📈 Stock price lookup
* 📚 RAG (Retrieval-Augmented Generation)
* 💾 Persistent multi-thread chat history
* 📊 RAGAS-based evaluation pipeline

The RAG knowledge base is built using **FAISS**, while chat history is persisted using **SQLite**.

---

## ✨ Features

### 🧠 Multi-Turn Conversational Agent

* Powered by **LangGraph `StateGraph`**
* Supports multi-turn conversations
* Automatically routes tool calls using `tools_condition`

### 🛠️ Tool Integrations

| Tool           | Description                                        |
| -------------- | -------------------------------------------------- |
| 🔍 Web Search  | DuckDuckGo web search                              |
| 🧮 Calculator  | Addition, subtraction, multiplication and division |
| 📈 Stock Price | Stock price lookup using Alpha Vantage             |
| 📚 RAG Search  | Search over your own documents                     |

---

## 📚 Retrieval-Augmented Generation (RAG)

The chatbot provides a document-based knowledge base using **FAISS**.

### Supported Files

* PDF
* TXT
* MD

### RAG Pipeline

```text
Documents
    ↓
Document Loading
    ↓
Text Chunking
    ↓
OpenAI Embeddings
    ↓
FAISS Vector Store
    ↓
Similarity Search
    ↓
Relevant Context
    ↓
LLM
    ↓
Final Answer
```

The documents are:

* Chunked using LangChain text splitters
* Embedded using `text-embedding-3-small`
* Stored in a FAISS vector index
* Persisted to disk
* Incrementally updated when new files are uploaded

No application restart is required after adding new documents.

---

## 💾 Persistent Chat History

Chat conversations are stored using a local **SQLite database**.

```text
chatbot.db
```

This allows users to:

* Create new conversations
* Switch between previous conversations
* Resume existing conversations
* Maintain multiple chat threads

---

## 📖 Source Transparency

When the RAG system retrieves information from the knowledge base, the retrieved passages are displayed in an expandable:

> **Sources used**

panel.

This helps users understand where the generated answer came from.

---

## 📊 RAGAS Evaluation

The project includes an automated RAG evaluation pipeline using **RAGAS**.

The evaluation script:

```text
eval_rag.py
```

evaluates the RAG pipeline using:

* Faithfulness
* Answer Relevancy
* Context Precision
* Context Recall

Evaluation results are:

* Printed per question
* Calculated as overall averages
* Saved to:

```text
rag_eval_results.csv
```

---

# 🏗️ Project Structure

```text
LangGraph-RAG-Chatbot/
│
├── Chatbot_backend_database.py
│   └── LangGraph agent, tools, RAG index and SQLite checkpointer
│
├── Chatbot_frontend_database_tool.py
│   └── Streamlit UI, chat, file upload and thread history
│
├── eval_rag.py
│   └── RAGAS evaluation script
│
├── rag_data/
│   └── Source documents
│
├── rag_index/
│   └── Persisted FAISS index
│
├── chatbot.db
│   └── SQLite checkpoint database
│
├── .env
│   └── Environment variables
│
├── requirements.txt
│
└── README.md
```

> `rag_data/`, `rag_index/`, and `chatbot.db` are created at runtime.

---

# ⚙️ Requirements

### Software

* Python 3.10+
* OpenAI API Key
* Alpha Vantage API Key

### Install Dependencies

```bash
pip install langgraph langchain-core langchain-openai langchain-community langchain-text-splitters faiss-cpu streamlit python-dotenv duckduckgo-search requests pandas datasets ragas
```

For reproducible installations, it is recommended to create a `requirements.txt` file.

---

# 🔑 Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
ALPHAVANTAGE_API_KEY=your_alpha_vantage_api_key_here
```

## ⚠️ Security Note

**Never commit your `.env` file or API keys to GitHub.**

Add the following to `.gitignore`:

```gitignore
.env
__pycache__/
*.pyc
chatbot.db
rag_index/
```

Also make sure the Alpha Vantage API key is **not hardcoded** inside:

```text
Chatbot_backend_database.py
```

Instead, load it using:

```python
import os

ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY")
```

---

# 🚀 Running the Application

## 1. Clone the Repository

```bash
git clone <your-github-repository-url>
```

Navigate into the project:

```bash
cd LangGraph-RAG-Chatbot
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install them directly:

```bash
pip install langgraph langchain-core langchain-openai langchain-community langchain-text-splitters faiss-cpu streamlit python-dotenv duckduckgo-search requests pandas datasets ragas
```

---

## 4. Configure API Keys

Create:

```text
.env
```

and add:

```env
OPENAI_API_KEY=your_openai_api_key_here
ALPHAVANTAGE_API_KEY=your_alpha_vantage_api_key_here
```

---

## 5. Run the Streamlit Application

```bash
streamlit run Chatbot_frontend_database_tool.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open that URL in your browser.

---

# 💬 Using the Application

### 🆕 New Chat

Starts a fresh conversation thread.

### 📚 Knowledge Base

Upload:

* PDF
* TXT
* Markdown files

Then click:

```text
Add to Knowledge Base
```

The documents will be processed and added to the FAISS index.

### 💾 My Conversations

Switch between previously saved chat threads.

Conversations are persisted in:

```text
chatbot.db
```

### 🤖 Ask Questions

Ask questions normally.

The LangGraph agent automatically decides whether to:

```text
Answer directly
      OR
Call a tool
```

Available tools:

```text
🔍 Web Search
🧮 Calculator
📈 Stock Price
📚 RAG Search
```

---

# 🧩 Architecture

```text
                    User
                      │
                      ▼
              ┌──────────────┐
              │   Streamlit  │
              │      UI      │
              └──────┬───────┘
                     │
                     ▼
              ┌──────────────┐
              │  LangGraph   │
              │  StateGraph  │
              └──────┬───────┘
                     │
                     ▼
              ┌──────────────┐
              │  chat_node   │
              │     LLM      │
              └──────┬───────┘
                     │
              Needs Tool?
                /        \
              Yes         No
               │           │
               ▼           ▼
        ┌────────────┐   Final Answer
        │  ToolNode  │       │
        └─────┬──────┘       │
              │              │
              └──────►───────┘
                     │
                     ▼
             Sources + Answer
                     │
                     ▼
              SQLite Checkpoint
                 chatbot.db
```

---

# 🔄 LangGraph Workflow

The `chat_node` invokes the LLM using the current conversation history.

If the LLM requests a tool call:

```text
chat_node
    ↓
tools_condition
    ↓
ToolNode
    ↓
chat_node
```

If no tool is required:

```text
chat_node
    ↓
Final Answer
```

The SQLite checkpointer stores the graph state after each step, enabling persistent and resumable multi-thread conversations.

---

# 📊 Evaluating the RAG Pipeline

The RAG evaluation script is:

```text
eval_rag.py
```

Before running the evaluation:

1. Add documents to `rag_data/`
2. Make sure the FAISS index exists
3. Run the application once if necessary
4. Add real question/answer pairs to `GOLDEN_DATASET`

Example:

```python
GOLDEN_DATASET = [
    {
        "question": "What is the main topic of the document?",
        "answer": "The document explains ..."
    }
]
```

For meaningful evaluation, around **10–20 question/answer pairs** are recommended.

Run:

```bash
python eval_rag.py
```

Results will be saved as:

```text
rag_eval_results.csv
```

---

# 📈 RAGAS Metrics

| Metric            | Purpose                                                     |
| ----------------- | ----------------------------------------------------------- |
| Faithfulness      | Checks whether the answer is supported by retrieved context |
| Answer Relevancy  | Measures how relevant the answer is to the question         |
| Context Precision | Measures whether relevant information is ranked highly      |
| Context Recall    | Measures whether the required information was retrieved     |

---

# 🔮 Possible Improvements

Future improvements could include:

* [ ] Move Alpha Vantage API key to `.env`
* [ ] Add `requirements.txt`
* [ ] Add `pyproject.toml`
* [ ] Support DOCX files
* [ ] Support CSV files
* [ ] Add authentication
* [ ] Add user-specific knowledge bases
* [ ] Add cloud-based vector database
* [ ] Add streaming responses
* [ ] Add better RAG evaluation datasets
* [ ] Deploy the application publicly

---

# 🛡️ Security

If deploying publicly, authentication should be added.

Without authentication, users may be able to upload documents into the shared knowledge base.

**Never expose API keys in source code or GitHub repositories.**

---

# 📄 License

Add your preferred license here.

For example:

```text
MIT License
```

---

# 👨‍💻 Author

**Alankrit Upadhyay**

AI/ML | Generative AI | LangChain | LangGraph | RAG | Python

