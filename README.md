# Parking Chatbot

A parking space reservation chatbot with retrieval-augmented (RAG) Q&A, availability lookup, an admin approval workflow, and persistent reservation storage. Built with [LangGraph](https://github.com/langchain-ai/langgraph), Azure OpenAI, Chroma, SQLite, and the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/). It can run as a **Telegram bot** (via [aiogram](https://docs.aiogram.dev/)) or as a **CLI** — the CLI requires no Telegram setup and is the quickest way to try it out.

## Features

- **Conversational booking** — users chat naturally with an LLM agent to check parking rules, pricing, and availability, and to submit a reservation request.
- **RAG-powered Q&A** — static garage documentation (rules, pricing, FAQ, location, booking process) is embedded into a Chroma vector store and retrieved on demand.
- **Admin approval** — every reservation request goes through a HITL approval gate with Approve/Refuse buttons before being finalized (a Telegram admin group in Telegram mode, or an in-terminal prompt in CLI mode).
- **Persistent storage** — approved reservations are written to a SQLite database and appended to a human-readable audit log file.
- **Two front-ends, one workflow** — the Telegram bot ([src/tgbot.py](src/tgbot.py)) and the CLI ([src/cli.py](src/cli.py)) both drive the same LangGraph workflow and SQLite-backed checkpointer; only the transport layer differs.

## Architecture Overview

The system is a single Python process that runs an aiogram Telegram bot wired into a 3-node [LangGraph](https://github.com/langchain-ai/langgraph) state graph. Each Telegram chat maps to its own graph "thread" (session), checkpointed in memory.

```mermaid
flowchart TD
    U["User (Telegram)"] -->|message| TG["tgbot.py<br/>chat_handler"]
    TG -->|astream| N1["Node: user_interaction<br/>(agent1_user.py)"]
    N1 -->|tools| RAG["Chroma vector store<br/>(vector_store.py)"]
    N1 -->|tools| SQL["SQLite<br/>(database.py)"]
    N1 -->|router| END1(["END<br/>reply sent to user"])
    N1 -->|reservation_data present| N2["Node: admin_approval<br/>(agent2_admin.py)"]
    N2 -->|Approve / Refuse buttons| ADM["Admin group (Telegram)"]
    ADM -->|callback_query| TG2["tgbot.py<br/>admin_decision_handler"]
    TG2 -->|update_state + resume astream| N3["Node: db_recording<br/>(node3_writing.py)"]
    N3 -->|MCP stdio client| MCP["mcp_server.py<br/>write_reservation_to_file"]
    MCP --> LOG["confirmed_reservations.txt"]
    N3 -->|INSERT| SQL
    N3 -->|loop back| N1
```

### The graph (`src/workflow.py`)

| Node | Function | Purpose |
|---|---|---|
| `user_interaction` | `user_interaction_node` ([src/agent1_user.py](src/agent1_user.py)) | Talks to the user, answers questions via RAG, checks availability, and escalates a completed reservation request |
| `admin_approval` | `admin_approval_node` ([src/agent2_admin.py](src/agent2_admin.py)) | Posts the reservation to the admin Telegram group with Approve/Refuse buttons |
| `db_recording` | `db_recording_node` ([src/node3_writing.py](src/node3_writing.py)) | Persists an approved reservation via the MCP server and SQLite |

**Routing (`router`)**: after `user_interaction` runs, the graph checks the shared state —
- if `admin_decision` is already set → `END` (the decision has been delivered to the user)
- else if `reservation_data` is set (and no decision yet) → go to `admin_approval`
- otherwise → `END` (plain conversational turn)

**Edges**: `admin_approval → db_recording → user_interaction` (loops back so the next user message is handled by the same node).

**Execution control**:
- `MemorySaver()` checkpointer keeps per-thread state in memory (state is lost on process restart).
- `interrupt_before=["db_recording"]` pauses the graph right after admin approval/refusal is requested, so recording only happens once an admin decision is injected into state.
- `thread_id` = the Telegram `chat_id`, so each user conversation is an independent, resumable graph thread.

### Shared state (`src/state.py`)

```python
class WorkflowState(TypedDict):
    messages: Annotated[list, add_messages]   # LangChain message history
    reservation_data: Optional[dict]          # populated by escalate_reservation tool
    admin_decision: Optional[str]             # "APPROVED" or "REFUSED"
    user_profile: Optional[dict]              # cached name/car/last booking info
```

## Agent & Server Logic

### `src/agent1_user.py` — user interaction agent

A ReAct-style agent (`build_agent()`) backed by `AzureChatOpenAI` (temperature `0`), run per turn by `user_interaction_node(state)`. The system prompt instructs the agent to collect first name, last name, car plate, vehicle type, and start/end time, then check the user's profile for repeat bookings, resolve the parking zone from vehicle type, confirm availability, and escalate. Available tools:

| Tool | Purpose |
|---|---|
| `search_garage_documents()` | Semantic search over the Chroma-backed static documentation (rules, pricing, FAQ, location, booking process) |
| `check_spot_availability(start_time, end_time, zone_letter)` | Queries SQLite for a free spot in the given zone/time window |
| `get_current_datetime()` | Returns the current timestamp, used for relative date reasoning |
| `escalate_reservation()` | Serializes the collected reservation details into `reservation_data` for the admin workflow |

When an `admin_decision` is already present in state (i.e. the graph resumed after approval/refusal), the node instead delivers the decision to the user, updates `user_profile`, and clears the escalation state.

### `src/agent2_admin.py` — admin approval node

`admin_approval_node(state, config)` formats an HTML message (name, spot, car, time range) and sends it to `ADMIN_GROUP_ID` via the injected Telegram bot instance, with an inline keyboard:
- ✅ Approve → `callback_data = admin_approve_{user_chat_id}`
- ❌ Refuse → `callback_data = admin_refuse_{user_chat_id}`

### `src/node3_writing.py` — persistence node

`db_recording_node(state)` runs once the graph resumes with an admin decision:
1. If `admin_decision == "APPROVED"`, it opens an MCP `stdio` client session against `src/mcp_server.py` (spawned as a subprocess for that call) and invokes the `write_reservation_to_file` tool.
2. It calls `save_reservation_to_sqlite(res_data)`, inserting the reservation into the `Reservations` table.

### `src/mcp_server.py` — MCP file-logging server

A `FastMCP` server exposing a single tool:

```python
write_reservation_to_file(
    first_name, last_name, car_number, spot_number, start_time, end_time
) -> str
```

It appends a pipe-delimited line to `data/confirmed_reservations.txt`:

```
Name | Car Number | Spot: <spot> | <start> to <end> | <approval timestamp>
```

The server communicates over **stdio**, not a network port. It is not a long-running daemon — `node3_writing.py` spawns a fresh subprocess for each approved reservation via `StdioServerParameters`.

### `src/vector_store.py` — RAG vector store

Builds/loads a persistent Chroma collection (`parking_static`) from the `.txt` files in `data/docs/`:
- `read_docs_from_disk()` — loads all docs into memory
- `docs_to_chunks()` — splits with `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=100`)
- `build_vector_store()` — creates/reuses the Chroma DB persisted at `data/chroma_db`, embedding with `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace embeddings, auto-detecting MPS/CUDA/CPU)
- `get_retriever(vector_store, k=5)` / `load_docs_and_get_retriever()` — returns a similarity-search retriever (top-`K` results)


### `src/database.py` — SQLite schema & seed data

```sql
Parking_Spaces(space_id PK, spot_number UNIQUE, is_active)
Reservations(reservation_id PK, first_name, last_name, car_number,
             space_id FK, start_time, end_time, created_at)
```

`create_database()` creates both tables (with foreign keys enabled). `seed_database()` seeds 410 spots across 5 zones plus accessible spaces:

| Zone | Spots | Floor / Use |
|---|---|---|
| A | 80 | Ground floor |
| B | 90 | Floor 1 |
| C | 90 | Floor 2 — compact vehicles |
| D | 80 | Floor 3 — SUV / large vehicles |
| E | 70 | Floor 4 — EV |
| DIS | 40 | Accessible spaces |

### `src/tgbot.py` — Telegram bot integration

Built on **aiogram**. Wires the compiled LangGraph app (`build_workflow()`) into three handlers:

| Handler | Trigger | Behavior |
|---|---|---|
| `command_start_handler` | `/start` | Sends a welcome message |
| `chat_handler` | any text message | If the graph is paused awaiting admin review, tells the user to wait; otherwise streams the message through the graph (`app.astream()`, `thread_id=chat_id`) and relays AI replies, catching the expected `GraphInterrupt` |
| `admin_decision_handler` | Approve/Refuse callback query | Parses the callback data, edits the admin message with the decision, injects `admin_decision` via `app.update_state()`, resumes the graph, and relays the final message back to the user |
| `start()` | — | Entry point; starts `dp.start_polling(bot)` |

## Project Structure

```
main.py                       # entry point: python main.py [--cli]
pyproject.toml                # project metadata & dependencies (Python 3.13+)
data/
  docs/                       # static garage docs, embedded into Chroma for RAG
  sql/parking.db              # SQLite database (spaces + reservations)
  chroma_db/                  # persisted Chroma vector store
  confirmed_reservations.txt  # audit log written by the MCP server
src/
  config.py                   # env vars, paths, model/RAG constants
  state.py                     # WorkflowState schema
  workflow.py                 # LangGraph graph definition
  agent1_user.py               # Node 1: user interaction agent + tools
  agent2_admin.py               # Node 2: admin approval message
  node3_writing.py             # Node 3: persistence (MCP + SQLite)
  mcp_server.py                 # MCP stdio server (file logging tool)
  vector_store.py              # Chroma RAG build/load/retriever
  database.py                  # SQLite schema creation & seeding
  tgbot.py                      # Telegram bot (aiogram) wiring
  cli.py                        # CLI front-end (terminal chat + in-terminal admin approval)
notebooks/                    # exploratory notebook (RAG/chatbot prototyping)
```

## Setup & Installation

**Prerequisites**: Python 3.13+ and an Azure OpenAI deployment. A Telegram bot token is only needed if you plan to run the Telegram front-end (not required for CLI mode).

1. Install dependencies (this project uses [`uv`](https://docs.astral.sh/uv/); `pip install -e .` also works):
   ```bash
   uv sync
   ```
2. Create a `.env` file in the project root with:

   | Variable | Description |
   |---|---|
   | `AZURE_OPENAI_API_KEY` | Azure OpenAI API key |
   | `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL |
   | `DEPLOYMENT_NAME` | Azure OpenAI deployment/model name |
   | `API_VERSION` | Azure OpenAI API version |
   | `TELEGRAM_TOKEN` | Telegram bot token (from BotFather) — only needed for Telegram mode |
   | `TELEGRAM_ADMIN` | Telegram chat/group ID that receives approval requests — only needed for Telegram mode |

3. **First run only** — initialize the SQLite database. `create_database()` / `seed_database()` in [main.py](main.py) are commented out by default; uncomment them for the first run to create the schema and seed the 410 parking spots, then comment them out again for subsequent runs.

## Running the Application

There is nothing else to start separately in either mode — the MCP server ([src/mcp_server.py](src/mcp_server.py)) is spawned automatically as a subprocess (`python -m src.mcp_server`) whenever a reservation is approved, and the Chroma vector store is built lazily on first use.

### CLI mode (recommended for quick testing)

```bash
uv run main.py --cli
# or: python main.py --cli
```

No Telegram token or admin chat is required. This runs a terminal chat loop ([src/cli.py](src/cli.py)) wired into the same LangGraph workflow and SQLite checkpointer as the Telegram bot:
1. Chat naturally at the `You:` prompt to ask questions or request a reservation.
2. Once the agent escalates a reservation, the pending request is printed to the console and you're prompted `Admin decision (approve/refuse):` — simulating the Telegram admin's Approve/Refuse buttons in the same terminal.
3. On approval, the reservation is written to SQLite and appended to `confirmed_reservations.txt`; you'll see the outcome printed as the next `Bot:` message.
4. Type `exit` or `quit` to leave.

### Telegram mode

```bash
uv run main.py
# or: python main.py
```

This starts the Telegram bot polling loop and the LangGraph workflow engine.

**Using the bot**:
1. Message the bot `/start` on Telegram to begin.
2. Chat naturally to ask questions or request a reservation; the agent collects the required details and checks availability.
3. Once escalated, the configured admin group receives a message with Approve/Refuse buttons.
4. On approval, the reservation is written to SQLite and appended to `confirmed_reservations.txt`; the user is notified of the outcome.

## Performance and Load Testing
Run all checks (retriever + MCP writes + SQLite concurrent read load):

```bash
uv run -m src.performance_testing --mode all --concurrency 10 --requests-per-worker 20 --writes 20
```

Run only performance checks:

```bash
uv run -m src.performance_testing --mode perf --writes 30
```

Run only load checks:

```bash
uv run -m src.performance_testing --mode load --concurrency 20 --requests-per-worker 50
```

Save JSON report:

```bash
uv run -m src.performance_testing --mode all --out data/perf_report.json
```

Result of running testing:

```json
(base) mac@mac parking_chatbot % uv run -m src.performance_testing                                                                     
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Database 'parking_bot.db' created successfully with all tables!
Inserted 0 new parking spaces (450 total defined).
Database seeding complete!
{
  "mode": "all",
  "generated_at": "2026-07-23 18:27:38",
  "results": [
    {
      "component": "retriever_quality",
      "k": 3,
      "queries": 5,
      "avg_precision_at_k": 0.4333,
      "avg_recall_at_k": 1.0,
      "per_query": [
        {
          "query": "What are the parking prices?",
          "relevant_sources": [
            "pricing"
          ],
          "retrieved_sources": [
            "pricing",
            "faq",
            "rules_and_policies"
          ],
          "unique_retrieved_sources": [
            "pricing",
            "faq",
            "rules_and_policies"
          ],
          "precision_at_k": 0.3333,
          "recall_at_k": 1.0
        },
        {
          "query": "Where is the parking location?",
          "relevant_sources": [
            "location"
          ],
          "retrieved_sources": [
            "location",
            "location",
            "general_info"
          ],
          "unique_retrieved_sources": [
            "location",
            "general_info"
          ],
          "precision_at_k": 0.5,
          "recall_at_k": 1.0
        },
        {
          "query": "How do I make a reservation?",
          "relevant_sources": [
            "booking_process"
          ],
          "retrieved_sources": [
            "rules_and_policies",
            "faq",
            "booking_process"
          ],
          "unique_retrieved_sources": [
            "rules_and_policies",
            "faq",
            "booking_process"
          ],
          "precision_at_k": 0.3333,
          "recall_at_k": 1.0
        },
        {
          "query": "What rules should I follow?",
          "relevant_sources": [
            "rules_and_policies"
          ],
          "retrieved_sources": [
            "faq",
            "rules_and_policies",
            "rules_and_policies"
          ],
          "unique_retrieved_sources": [
            "faq",
            "rules_and_policies"
          ],
          "precision_at_k": 0.5,
          "recall_at_k": 1.0
        },
        {
          "query": "What general information do you have?",
          "relevant_sources": [
            "general_info"
          ],
          "retrieved_sources": [
            "general_info",
            "general_info",
            "booking_process"
          ],
          "unique_retrieved_sources": [
            "general_info",
            "booking_process"
          ],
          "precision_at_k": 0.5,
          "recall_at_k": 1.0
        }
      ]
    },
    {
      "component": "retriever",
      "queries": 5,
      "documents_returned": 15,
      "count": 5,
      "avg_ms": 12.66,
      "p95_ms": 16.9,
      "p99_ms": 17.96,
      "max_ms": 18.22
    },
    {
      "component": "mcp_write",
      "iterations": 20,
      "success_count": 20,
      "throughput_writes_per_sec": 15541.52,
      "output_path": "data/perf_confirmed_reservations.txt",
      "count": 20,
      "avg_ms": 0.06,
      "p95_ms": 0.08,
      "p99_ms": 0.19,
      "max_ms": 0.22
    },
    {
      "component": "sqlite_load",
      "concurrency": 10,
      "requests_per_worker": 20,
      "total_requests": 200,
      "success_count": 200,
      "fail_count": 0,
      "throughput_requests_per_sec": 5349.12,
      "count": 200,
      "avg_ms": 1.81,
      "p95_ms": 2.5,
      "p99_ms": 2.75,
      "max_ms": 3.05
    }
  ]
}
```
## Data & Storage

| Location | Purpose |
|---|---|
| `data/docs/*.txt` | Source documents for RAG (booking process, FAQ, general info, location, pricing, rules & policies) |
| `data/chroma_db/` | Persisted Chroma embeddings for the documents above |
| `data/sql/parking.db` | SQLite database — `Parking_Spaces` and `Reservations` tables |
| `confirmed_reservations.txt` | Append-only audit log of approved reservations, written by the MCP tool |

## Known Limitations

- No Docker or CI/CD configuration is included; deployment is a single manual `python main.py` process.
