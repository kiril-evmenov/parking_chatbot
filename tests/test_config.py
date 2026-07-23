import importlib

import src.config as config


def test_config_reads_azure_env_vars(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "my-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("DEPLOYMENT_NAME", "my-deployment")
    monkeypatch.setenv("API_VERSION", "2099-01-01")

    reloaded = importlib.reload(config)
    try:
        assert reloaded.API_KEY == "my-key"
        assert reloaded.ENDPOINT == "https://example.openai.azure.com"
        assert reloaded.DEPLOYMENT_NAME == "my-deployment"
        assert reloaded.API_VERSION == "2099-01-01"
    finally:
        importlib.reload(config)


def test_config_reads_telegram_env_vars(monkeypatch):
    monkeypatch.setenv("TELEGRAM_TOKEN", "999:ABC")
    monkeypatch.setenv("TELEGRAM_ADMIN", "-42")

    reloaded = importlib.reload(config)
    try:
        assert reloaded.TELEGRAM_TOKEN == "999:ABC"
        assert reloaded.ADMIN_GROUP_ID == "-42"
    finally:
        importlib.reload(config)


def test_config_paths_and_constants():
    assert str(config.DOCS_DIR) == "data/docs"
    assert config.SQLITE_PATH == "./data/sql/parking.db"
    assert config.CHROMA_DIR == "./data/chroma_db"
    assert config.EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.CHUNK_SIZE == 1000
    assert config.CHUNK_OVERLAP == 100
    assert config.K == 3
