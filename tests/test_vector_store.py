import sys
from unittest.mock import MagicMock

import src.vector_store as vector_store


def test_get_device_prefers_mps_when_available(monkeypatch):
    torch_mock = MagicMock()
    torch_mock.backends.mps.is_available.return_value = True
    torch_mock.cuda.is_available.return_value = False
    monkeypatch.setitem(sys.modules, "torch", torch_mock)

    assert vector_store.get_device() == "mps"


def test_get_device_falls_back_to_cpu(monkeypatch):
    torch_mock = MagicMock()
    torch_mock.backends.mps.is_available.return_value = False
    torch_mock.cuda.is_available.return_value = False
    monkeypatch.setitem(sys.modules, "torch", torch_mock)

    assert vector_store.get_device() == "cpu"


def test_docs_to_chunks_preserves_source_metadata():
    docs = {"faq": "Question one. Question two. Question three."}

    chunks = vector_store.docs_to_chunks(docs)

    assert len(chunks) >= 1
    assert all(chunk.metadata["source"] == "faq" for chunk in chunks)
    assert "".join(chunk.page_content for chunk in chunks).replace(" ", "") or chunks[0].page_content


def test_docs_to_chunks_splits_long_documents_into_multiple_chunks():
    long_text = ". ".join(f"Sentence number {i}" for i in range(500))
    docs = {"long_doc": long_text}

    chunks = vector_store.docs_to_chunks(docs)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "long_doc" for chunk in chunks)


def test_read_docs_from_disk_loads_txt_files(tmp_path, monkeypatch):
    (tmp_path / "faq.txt").write_text("Some FAQ content", encoding="utf-8")
    (tmp_path / "pricing.txt").write_text("Some pricing content", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("Not a txt file", encoding="utf-8")

    monkeypatch.setattr(vector_store, "DOCS_DIR", tmp_path)

    docs = vector_store.read_docs_from_disk()

    assert set(docs.keys()) == {"faq", "pricing"}
    assert docs["faq"] == "Some FAQ content"
    assert docs["pricing"] == "Some pricing content"


def test_get_retriever_calls_as_retriever_with_k():
    fake_vector_store = MagicMock()

    result = vector_store.get_retriever(fake_vector_store, k=3)

    fake_vector_store.as_retriever.assert_called_once_with(
        search_type="similarity", search_kwargs={"k": 3}
    )
    assert result is fake_vector_store.as_retriever.return_value
