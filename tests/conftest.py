"""
Shared pytest fixtures and global test setup.

IMPORTANT: `src/config.py` reads required environment variables (Azure OpenAI
credentials, Telegram token, etc.) at *import* time via `os.getenv(...)`, and
`src/agent1_user.py` goes further by instantiating a real `AzureChatOpenAI`
client and building a full RAG agent (embeddings + Chroma) at *module import*
time (`agent_1 = build_agent()`). `src/workflow.py` and `src/tgbot.py`
transitively import `agent1_user`, so importing any of those modules would
normally require real credentials, network access, and a local embeddings
model.

To keep the test suite fast, deterministic, and runnable offline/in CI, this
conftest:
  1. Sets dummy environment variables before any `src.*` module is imported.
  2. Globally patches `AzureChatOpenAI` and `load_docs_and_get_retriever`
     *before* `src.agent1_user` is ever imported, so its module-level
     initialization uses mocks instead of hitting real services.
"""

import os
from unittest.mock import MagicMock, patch

# --- 1. Dummy environment variables (must happen before any src.* import) ---
os.environ.setdefault("AZURE_OPENAI_API_KEY", "test-api-key")
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://test.openai.azure.com")
os.environ.setdefault("DEPLOYMENT_NAME", "test-deployment")
os.environ.setdefault("API_VERSION", "2024-02-15-preview")
os.environ.setdefault("TELEGRAM_TOKEN", "123456:TEST-TOKEN")
os.environ.setdefault("TELEGRAM_ADMIN", "-1000000000")

import pytest  # noqa: E402

# --- 2. Global patches for heavy import-time side effects ---
# Started here (module scope, at collection time) and intentionally never
# stopped, since they must remain active for the lifetime of the test session
# for any module that imports `src.agent1_user` (directly or transitively).
import langchain_openai  # noqa: E402

_azure_llm_patch = patch.object(
    langchain_openai, "AzureChatOpenAI", MagicMock(name="AzureChatOpenAIMock")
)
_azure_llm_patch.start()

import src.vector_store as vector_store  # noqa: E402

_retriever_patch = patch.object(
    vector_store,
    "load_docs_and_get_retriever",
    MagicMock(return_value=MagicMock(name="RetrieverMock")),
)
_retriever_patch.start()


@pytest.fixture
def tmp_sqlite_db(tmp_path, monkeypatch):
    """Creates a fresh temp SQLite DB with the app schema and points every
    module that already cached `SQLITE_PATH` at it."""
    import src.agent1_user as agent1_user
    import src.config as config
    import src.database as database
    import src.node3_writing as node3_writing

    db_path = str(tmp_path / "parking_test.db")

    monkeypatch.setattr(config, "SQLITE_PATH", db_path)
    monkeypatch.setattr(database, "SQLITE_PATH", db_path)
    monkeypatch.setattr(node3_writing, "SQLITE_PATH", db_path)
    monkeypatch.setattr(agent1_user, "SQLITE_PATH", db_path)

    database.create_database()

    return db_path


@pytest.fixture
def sample_workflow_state():
    return {
        "messages": [],
        "reservation_data": None,
        "admin_decision": None,
        "user_profile": None,
    }
