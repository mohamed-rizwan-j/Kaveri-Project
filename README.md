# Midstone G04: Shared LLM Client

A reusable OpenAI-compatible chat client for the Midstone assistant. It supports genuine response streaming, bounded HTTP 429 retries, per-conversation message history, and allowlisted Python function tools. This workspace also includes a loader for the personalized Midstone 2 CSV dataset and a three-turn Ollama demonstration that queries actual database revenue.

## Prerequisites

- Windows with Python 3.10 or newer
- Ollama running locally
- The personalized Midstone 2 data pack from the LMS, including its `data_dictionary.md`
- The currently verified local model: `llama3.2:3b` (tool-call tested)

The project does not download models. If the model is missing, select a model already installed with Ollama or install one manually.

## Install

From this project folder, create and activate a virtual environment in PowerShell, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Ollama configuration

Check that Ollama is running and confirm the installed models:

```powershell
ollama list
Invoke-WebRequest http://localhost:11434/api/tags
```

Copy `.env.example` to `.env` if you do not already have a local `.env`. Set `LLM_MODEL` to an installed tool-capable model. The verified configuration in this workspace is:

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.2:3b
LLM_TIMEOUT=300
```

Ollama's local OpenAI-compatible endpoint does not require a paid API key. `.env` is excluded from Git.

## Use the shared client

Create one `Conversation` per chat session. It keeps the message history between calls to
`ask()`. To enable function calling, provide both the model-facing tool schema and a mapping
from each tool name to the Python function that is allowed to run:

```python
from src.llm_client import Conversation, LLMClient, tool_spec

def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": "shipped"}  # Replace with your application lookup.

lookup_tool = tool_spec(
    "lookup_order",
    "Look up an order by its ID",
    properties={"order_id": {"type": "string"}},
    required=["order_id"],
)
conversation = Conversation(
    LLMClient(),
    tools=[lookup_tool],
    functions={"lookup_order": lookup_order},
)
answer = conversation.ask(
    "Check order A-123",
    on_token=lambda token: print(token, end="", flush=True),
)
```

The `on_token` callback receives each streamed text chunk. A turn can disable tool use with
`conversation.ask("Answer without tools", allow_tools=False)`. Register only functions that
are safe for model-selected arguments to call; tool schemas describe inputs but do not
authorize or validate application access by themselves.

The client retries HTTP 429 rate limits up to five total attempts. It honors a valid
`Retry-After` header and otherwise waits 1, 2, 4, then 8 seconds between attempts. Other HTTP
errors are raised to the caller without retrying.

## Database setup

Extract your own Midstone 2 pack into `data/raw/`. It must contain:

```text
regions.csv
customers.csv
products.csv
orders.csv
order_items.csv
data_dictionary.md
```

Create the cleaned CSV copies and SQLite database:

```powershell
python load_db.py
```

The loader removes duplicate rows, trims text, normalizes dates, checks required fields and foreign keys, and requires exactly 128 cleaned customers. It writes cleaned data to `data/clean/` and creates `data/midstone2.db`. It refuses to overwrite an existing database. The original CSVs remain in `data/raw/` unchanged.

Configure the local database URL in `.env`:

```dotenv
DATABASE_URL=sqlite:///./data/midstone2.db
```

The demo's `get_revenue(country, year)` reads `SUM(orders.total_amount)`, joined to `customers`, for the selected country and calendar-year date range. Cancelled orders have zero `total_amount` according to the data dictionary.

## Run the three-turn demonstration

With the database loaded and Ollama running:

```powershell
python chat_demo.py
```

The demo asks what the assistant can do, requests Germany's 2024 revenue using the registered database tool, then asks a follow-up that refers to the first turn. It streams responses and appends actual API, tool, and timing events to `run_log.jsonl`. The log and local datasets/database are ignored by Git because they can contain private business data.

## Run tests

```powershell
python -m pytest tests/ -v
python -m compileall -q src chat_demo.py load_db.py tests
```

Unit tests mock the API and do not require Ollama or a database call.

## Expected workflow

1. Obtain and extract your own Midstone 2 data pack.
2. Install dependencies and configure Ollama in `.env`.
3. Run `python load_db.py` to validate, clean, and load the data.
4. Set `DATABASE_URL` to the generated SQLite database.
5. Run the unit tests and syntax check.
6. Run `python chat_demo.py` and inspect the generated JSONL log locally.

## Project files

- `src/llm_client.py`: reusable LLM client, conversation history, retries, and tools
- `chat_demo.py`: SQLAlchemy revenue tool and three-turn streaming demo
- `load_db.py`: validated CSV cleaner and SQLite loader
- `tests/test_llm_client.py`: mocked client and retry tests
- `data/raw/`, `data/clean/`, `data/midstone2.db`: local personalized data and database (ignored by Git)
