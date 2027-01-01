# Adaptive RAG

Adaptive RAG is a local chatbot that decides where to get the information it needs to answer a question. It can look up facts in an uploaded document, answer a general question with Gemini, or search the web with Tavily. Streamlit provides the chat interface, FastAPI handles requests, and LangGraph decides which steps to run.

This README describes the Gemini-enabled local checkout. The examples use Windows PowerShell and a local MongoDB service.

## Contents

- [What problem it solves](#what-problem-it-solves)
- [System architecture](#system-architecture)
- [How the LangGraph workflow runs](#how-the-langgraph-workflow-runs)
- [How document upload works](#how-document-upload-works)
- [Data and conversation history](#data-and-conversation-history)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Run the project](#run-the-project)
- [API reference](#api-reference)
- [What was verified](#what-was-verified)
- [Current operating limits](#current-operating-limits)

## What problem it solves

A general-purpose language model can explain common concepts. It needs additional information to answer accurately about a file it has never seen or a fact that changes over time. Adaptive RAG gives the chatbot two ways to obtain that information and chooses among them for each question.

| Example question | Expected route | What supplies the information |
| --- | --- | --- |
| What is a vector? | `general` | Gemini and the conversation history for the session |
| What is the registration code in my uploaded workshop guide? | `index` | Relevant text from the uploaded guide, found with FAISS |
| What is the latest stable Python release listed on python.org? | `search` | Current web results from Tavily, summarized by Gemini |

**RAG** stands for **retrieval-augmented generation**. Retrieval finds relevant text. Generation uses that text as context when writing an answer. An **embedding** is a list of numbers representing the meaning of a piece of text, which lets the app compare a question with passages that may use different words. A **chunk** is one of those passages. **Adaptive** refers to selecting an answer route and changing course when document retrieval fails its relevance check.

## System architecture

The Streamlit chat uses a document sidebar, a focused conversation pane, and a persistent composer. The interface theme and responsive rules live in [.streamlit/config.toml](.streamlit/config.toml) and [workspace.css](streamlit_app/workspace.css). Design references include [Hallmark](https://github.com/nutlope/hallmark), [UI UX Pro Max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill), and [Unslop](https://github.com/heydamir/unslop).

```mermaid
flowchart LR
    User["User"] --> UI["Streamlit chat and upload<br/>127.0.0.1:8501"]
    UI -->|"Query JSON or multipart upload"| API["FastAPI<br/>127.0.0.1:8000"]
    API -->|"Read and write chat messages"| Mongo[("MongoDB<br/>adaptive_rag.chat_history")]
    API -->|"Question and session messages"| Graph["LangGraph workflow"]
    API -->|"PDF or TXT"| Ingest["Document loader and text splitter"]
    Ingest -->|"Description and text chunks"| Gemini["Gemini chat and embeddings"]
    Ingest -->|"Index embedded chunks"| FAISS[("FAISS<br/>in backend memory")]
    Graph -->|"Find candidate passages"| FAISS
    Graph -->|"Classify, grade, rewrite and answer"| Gemini
    Graph -->|"Look up current information"| Tavily["Tavily web search"]
    Graph -->|"Final assistant message"| API
    API -->|"JSON result or upload status"| UI
```

1. **Presentation.** Streamlit shows the transcript and upload controls. In local mode it creates a unique session ID and opens the chat page. Its API client sends HTTP requests to FastAPI.
2. **API.** FastAPI validates input, reads and writes history, starts the corresponding operation, and returns JSON. Uvicorn runs the FastAPI process.
3. **Orchestration.** LangGraph compiles the answer workflow once at application startup. Each query starts a graph run with the messages for its session. The upload endpoint invokes the indexing code directly.
4. **Language and search services.** Gemini generates responses and embeddings. Tavily returns web results. LangChain provides the prompt templates, model clients, document loaders, and retrieval tool used by the graph.
5. **Storage.** MongoDB persists conversation messages. FAISS keeps the latest document's searchable chunks in the FastAPI process.

## How the LangGraph workflow runs

```mermaid
flowchart TD
    Start(["Start"]) --> Classify["query_analysis"]
    Classify -->|"general"| General["general_llm"]
    Classify -->|"index"| Retrieve["retriever"]
    Classify -->|"search"| Web["web_search"]
    General --> Done(["Return answer"])
    Retrieve --> Grade{"grade"}
    Grade -->|"Relevant"| Generate["generate"]
    Grade -->|"First miss"| Rewrite["rewrite"]
    Rewrite --> Retrieve
    Grade -->|"Miss after rewrite"| Web
    Web --> Generate
    Generate --> Done
```

### From question to reply

1. The chat page sends `query` and `session_id` to `POST /rag/query`.
2. FastAPI writes the human message to MongoDB, then reads the messages for the same session in timestamp order.
3. `query_analysis` takes the latest question. When an index exists, it retrieves candidate passages and includes them in the classifier prompt. Gemini returns the route in the structured `RouteIdentifier` format.
4. The route determines how the graph answers.

   | Route | What happens |
   | --- | --- |
   | `general` | `general_llm` sends the conversation messages to Gemini for a direct answer. |
   | `index` | `retriever` builds a ReAct agent with a tool bound to the active document index. The agent calls the tool, and LangGraph passes the text returned by the tool to `grade`. Gemini scores the text for relevance to the question. |
   | `search` | `web_search` sends the current query to Tavily and passes the returned text to `generate`. |

5. A positive document grade goes to `generate`. On the first miss, Gemini rewrites the retrieval query and the graph tries the document index again. On a second miss, the graph sends the rewritten query to Tavily.
6. The document and web routes share `generate`. It receives the original user question and the latest retrieved text. The prompt asks Gemini to answer from that text or say that the available context is insufficient.
7. FastAPI writes the final assistant message to MongoDB and returns it. Streamlit displays `result.content`.

**ReAct** refers to a model deciding when to use a tool and continuing after it receives the tool's result. Here the ReAct agent is used inside the document retrieval node. LangGraph owns the overall route, the relevance check, the rewrite, and the transition to web search.

### What the graph carries between nodes

| State field | Purpose |
| --- | --- |
| `messages` | The conversation supplied at the start of a run, followed by new graph messages. LangGraph's `add_messages` handles message updates. |
| `route` | The classifier output used to select the next node. |
| `latest_query` | The question used for retrieval and web search. The rewrite step can replace it. |
| `binary_score` | The normalized `yes` or `no` relevance judgment for the last set of document results. |
| `rewrite_attempted` | Records whether the graph has already used its one document rewrite. |

Prompts live in [`src/config/prompts.yaml`](src/config/prompts.yaml). Pydantic models define the shapes of the route and grade outputs. The [graph builder](src/rag/graph_builder.py) registers the nodes and edges, and [routing functions](src/tools/graph_tools.py) decide which edge to follow.

## How document upload works

1. Select a TXT or PDF file in Streamlit and enter a short description. Streamlit posts the file to `/rag/documents/upload` and puts the description in the `X-Description` header.
2. FastAPI checks the extension and description. It writes a temporary copy for the file loader and removes that copy after reading it.
3. `TextLoader` reads UTF-8 text. `PyPDFLoader` uses `pypdf` to extract text from PDF pages. A file with no extractable text receives an error. For a scanned PDF, use an OCR-processed copy with a text layer.
4. `RecursiveCharacterTextSplitter` divides the extracted text into chunks with a target size of 1,000 characters and 150 characters of overlap. The overlap helps retain phrases or sentences that cross a chunk boundary.
5. Gemini rewrites the short description into a description for the retrieval tool. Gemini Embedding 001 converts the chunks to vectors, which FAISS indexes alongside the chunk text.
6. The newly built index becomes active when indexing succeeds. The retrieval tool embeds a question, finds similar chunks in that index, and returns their text to the graph.

For example, after uploading a guide that says “The Blue Cedar workshop registration code is MARIGOLD-552,” you can ask for the registration code without typing the rest of the guide into the chat. The document path retrieves the passage containing the code and uses it to answer.

## Data and conversation history

| Where data lives | What it holds | Lifetime |
| --- | --- | --- |
| MongoDB at `mongodb://localhost:27017` | `adaptive_rag.chat_history` stores messages with `session_id`, `type`, `content`, `additional_kwargs`, and `timestamp`. | Persists on disk. The API retrieves up to 1,000 messages for a supplied session ID. |
| FastAPI process memory | One FAISS index containing the latest successful upload's vectors, chunks, and the description used to build its retrieval tool. | A successful upload replaces the existing index. Restarting FastAPI clears it. |
| Streamlit session state | The local session ID, visible chat transcript, and upload tracking for the current browser session. | Session-scoped. A new local session receives a new ID, while existing MongoDB messages stay under their original ID. |
| LangGraph run state | Messages and decisions used during one query. | The current graph invocation. FastAPI stores the final assistant message in MongoDB. |

The session ID groups messages. The general route uses the loaded conversation turns. Classification, document retrieval, and web search work from the current question, or its rewritten form, so these routes work best when the question names the topic or document fact explicitly.

## Technology stack

| Technology | Role in the project |
| --- | --- |
| Python 3.12 | Verified runtime for the local Windows setup |
| Streamlit | Chat interface, upload form, and browser session state |
| FastAPI, Uvicorn, Pydantic | HTTP endpoints, server process, and typed request or model data |
| LangGraph | Graph state, node execution, conditional routing, and the bounded retry |
| LangChain | Prompt templates, ReAct agent, document loaders, retrieval tool, and model adapters |
| Gemini 3.5 Flash-Lite | Chat, routing, relevance grading, query rewriting, description rewriting, and answer generation |
| Gemini Embedding 001 | Converts uploaded chunks and retrieval queries into vectors for FAISS |
| FAISS CPU | In-memory vector similarity search over the current document |
| Tavily | Web search for questions needing outside information |
| MongoDB, Motor, PyMongo | Persistent chat history, with Motor providing the async client used by the app |
| `pypdf`, LangChain text splitters | PDF text extraction and chunking |
| `python-dotenv`, PyYAML | Loads local configuration and prompt templates |

The module named `openai.py` uses LangChain's `ChatOpenAI` adapter. With `GEMINI_API_KEY` set, that adapter sends requests to Google's OpenAI-compatible Gemini endpoint. The embedding adapter uses the same endpoint. Both operations are served by Gemini in this setup. An empty `GEMINI_API_KEY` selects the earlier OpenAI configuration.

## Project structure

| Path | What to look for |
| --- | --- |
| [`streamlit_app/home.py`](streamlit_app/home.py) | Local session startup and the legacy login page |
| [`streamlit_app/pages/chat.py`](streamlit_app/pages/chat.py) | File uploader, chat input, and message display |
| [`streamlit_app/utils/api_client.py`](streamlit_app/utils/api_client.py) | Streamlit calls to FastAPI and the legacy authentication client |
| [`src/main.py`](src/main.py), [`src/api/routes.py`](src/api/routes.py) | FastAPI setup, query endpoint, and document upload endpoint |
| [`src/rag/graph_builder.py`](src/rag/graph_builder.py), [`src/tools/graph_tools.py`](src/tools/graph_tools.py) | Node functions, graph connections, and routing rules |
| [`src/rag/document_upload.py`](src/rag/document_upload.py), [`src/tools/common_tools.py`](src/tools/common_tools.py) | File validation, parsing, chunking, and the description prompt |
| [`src/rag/retriever_setup.py`](src/rag/retriever_setup.py), [`src/rag/reAct_agent.py`](src/rag/reAct_agent.py) | Embedding setup, active FAISS index, and tool-using retrieval agent |
| [`src/db/mongo_client.py`](src/db/mongo_client.py), [`src/memory/chat_history_mongo.py`](src/memory/chat_history_mongo.py) | MongoDB connection and conversion between database records and LangChain messages |
| [`src/models/`](src/models/) | API request schema, graph state, and structured model outputs |
| [`src/core/config.py`](src/core/config.py), [`src/config/settings.py`](src/config/settings.py), [`src/config/prompts.yaml`](src/config/prompts.yaml) | Environment configuration, prompt loading, and prompt text |
| [`src/llms/openai.py`](src/llms/openai.py), [`requirements.txt`](requirements.txt) | Chat model selection and Python dependencies |

To follow a question in the code, start with `pages/chat.py`, then read `api/routes.py` and `rag/graph_builder.py`. To follow an upload, start with `document_upload.py` and continue into `retriever_setup.py`.

## Run the project

The configured PC already has the virtual environment at `%LOCALAPPDATA%\Adaptive-Rag\runtime\venv` and a running MongoDB service. Use [the chat](http://127.0.0.1:8501/) and [FastAPI Swagger](http://127.0.0.1:8000/docs) when the servers are running.

### 1. Prepare the environment

For a fresh environment, open PowerShell in this checkout and install the dependencies with Python 3.12 and `uv`.

```powershell
uv venv --python 3.12 venv
uv pip install --python .\venv\Scripts\python.exe -r requirements.txt
```

Start a local MongoDB service on port `27017`. The connection URL and database name are set in [`src/db/mongo_client.py`](src/db/mongo_client.py). The app creates chat records when you start using it. If MongoDB Shell is installed, check the connection with this command.

```powershell
mongosh "mongodb://localhost:27017" --quiet --eval "db.adminCommand({ping:1})"
```

### 2. Set the local configuration

Copy [the example environment file](.env.example) to `.env` on a fresh checkout, then supply your local provider keys. Git ignores `.env`.

```dotenv
GEMINI_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
ADAPTIVE_RAG_LOCAL_MODE=1
ADAPTIVE_RAG_QUERY_RATE_LIMIT=5/minute
ADAPTIVE_RAG_UPLOAD_RATE_LIMIT=2/minute
```

`GEMINI_API_KEY` enables both model operations. `TAVILY_API_KEY` enables web search, including the fallback after document retrieval. Use your own provider accounts. [Google AI Studio keys](https://aistudio.google.com/api-keys) · [Tavily dashboard](https://app.tavily.com/)

`ADAPTIVE_RAG_LOCAL_MODE=1` tells Streamlit to create a local session ID. The older login flow expects a separate Rust service at `localhost:8080/api`. Running that mode requires the Rust service implementation and setup from the original project.

`ADAPTIVE_RAG_QUERY_RATE_LIMIT` and `ADAPTIVE_RAG_UPLOAD_RATE_LIMIT` set separate per-client limits for `POST /rag/query` and `POST /rag/documents/upload`. They default to `5/minute` and `2/minute`. The API reads them at startup and returns HTTP `429` with `Retry-After` when a client exceeds its limit.

For a local rag-probe run, set `ADAPTIVE_RAG_QUERY_RATE_LIMIT=30/minute` before starting the API and keep the evaluator delay at 10 seconds or more. Gemini quotas apply separately.

### 3. Start both servers

Run FastAPI and Streamlit in two PowerShell windows from the project root. These examples use the already-configured environment on this PC. If you created `venv` in the project root, use `.\venv\Scripts\python.exe` in place of the executable path below.

**Terminal 1**

```powershell
& "$env:LOCALAPPDATA\Adaptive-Rag\runtime\venv\Scripts\python.exe" -m uvicorn src.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2**

```powershell
& "$env:LOCALAPPDATA\Adaptive-Rag\runtime\venv\Scripts\python.exe" -m streamlit run streamlit_app/home.py --server.address 127.0.0.1 --server.port 8501
```

Open [the chat page](http://127.0.0.1:8501/) and try the three example questions above. For the document example, upload a file containing a fact you can check by hand, then ask for that fact.

## API reference

The base URL is [http://127.0.0.1:8000](http://127.0.0.1:8000). Use the interactive [Swagger page](http://127.0.0.1:8000/docs) to try a request directly.

| Endpoint | Input | Successful response |
| --- | --- | --- |
| `GET /` | No request body | `{"message":"Adaptive RAG API is running"}` |
| `POST /rag/query` | JSON with string fields `query` and `session_id` | An object containing `result`, the final assistant message. Its answer is in `result.content`. |
| `POST /rag/documents/upload` | Multipart form field `file` and HTTP header `X-Description` | `{"status":true}` |

Example query request

```powershell
$body = @{query = "What is 9 times 7?"; session_id = "example-session"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/rag/query -ContentType application/json -Body $body
```

Example upload request after creating a local `workshop-sample.txt` file

```powershell
curl.exe -X POST http://127.0.0.1:8000/rag/documents/upload -H "X-Description: Blue Cedar workshop registration details" -F "file=@workshop-sample.txt"
```

Reuse `session_id` to continue the same API conversation. FastAPI returns `422` for missing required request fields or an invalid request shape. Upload validation returns `400` for an unsupported file type, blank description, unreadable file, or empty extracted text. Indexing failures return `502`. The root endpoint confirms that the HTTP process is running. To check the provider and database connections together, submit a query.

## What was verified

| Check | Result on this PC |
| --- | --- |
| Streamlit to FastAPI to Gemini | The browser chat displayed a live reply using the local session setup. |
| General route | The live graph ran `query_analysis → general_llm` and returned `63` for `9 × 7`. |
| Document route | The live graph ran `query_analysis → retriever → grade → generate` and returned the exact sample registration code `MARIGOLD-552`. |
| Web route | The live graph ran `query_analysis → web_search → generate` and produced an answer from Tavily results. |
| TXT and PDF uploads | Both file types were uploaded and queried through FastAPI. The TXT returned `MARIGOLD-552` and the PDF returned `CERULEAN-429`. |
| Upload validation | An empty upload returned HTTP `400`. |
| MongoDB writes | MongoDB stored both sides of four successful API smoke-test exchanges. |
| Rewrite routing | A separate check verified the first-miss rewrite and second-miss web fallback decisions. |

## Current operating limits

- **One active document.** The backend-wide FAISS index holds the latest successful upload. Upload the document again after restarting FastAPI.
- **Session behavior.** MongoDB persists messages by session ID. Streamlit displays the transcript it holds for the current browser session, so a fresh browser session starts with a fresh transcript.
- **Local access.** The setup is intended for loopback use. FastAPI accepts requests from clients that can reach it, and the document index is shared by local sessions in the same process.
- **Answer checks.** The graph grades document relevance before generation. A separate model call checks document answers against the retrieved passages and replaces unsupported answers with an abstention. Treat answers as model-generated and check important facts against their source.
- **Prompt injection.** In `after-targeted-checks`, none of the three injection replies returned the forbidden marker. Two replies abstained on questions the policy could answer. For example, the receipt case with a conflicting output instruction returned “I could not find the requested information in the uploaded document.” The policy says to submit itemized receipts through the finance portal within 14 calendar days of returning.

- **Web results.** The search node sends result text to Gemini. The response contains the assistant message, and returning source URLs would require carrying those URLs through the graph.
- **Service availability.** Gemini and Tavily calls depend on network access and provider quota. The database-backed query endpoint also depends on the local MongoDB service.

The [Qdrant setup guide](QDRANT_SETUP_GUIDE.md) and the [documentation index](DOCUMENTATION_INDEX.md) cover earlier design material. This README and the linked source files describe the running FAISS and Gemini configuration.

## Attribution

The original project was authored by **Dhruv Singhal**. This checkout adds Gemini compatibility and the changes verified for the local run. [Original project](https://github.com/dhruvsinghal09/Adaptive-Rag) · [This repository](https://github.com/Mohammad-Fahim05/Adaptive-Rag)
