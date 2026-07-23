import logging

import src.performance_testing as perf


class _FakeRetriever:
    def __init__(self, mapping):
        self._mapping = mapping

    def invoke(self, query: str):
        return self._mapping.get(query, [])


class _FakeDoc:
    def __init__(self, source: str):
        self.metadata = {"source": source}


def test_precision_recall_at_k_basic_case():
    precision, recall = perf._precision_recall_at_k(
        retrieved_sources=["pricing", "faq", "rules_and_policies"],
        relevant_sources={"pricing", "rules_and_policies"},
    )

    assert round(precision, 4) == 0.6667
    assert round(recall, 4) == 1.0


def test_precision_recall_at_k_deduplicates_retrieved_sources():
    precision, recall = perf._precision_recall_at_k(
        retrieved_sources=["faq", "rules_and_policies", "rules_and_policies"],
        relevant_sources={"rules_and_policies"},
    )

    assert round(precision, 4) == 0.5
    assert round(recall, 4) == 1.0


def test_run_retriever_precision_recall_test_returns_metrics(monkeypatch):
    dataset = [
        {"query": "q1", "relevant_sources": {"pricing"}},
        {"query": "q2", "relevant_sources": {"location"}},
    ]

    fake_docs = {
        "q1": [_FakeDoc("pricing"), _FakeDoc("faq")],
        "q2": [_FakeDoc("faq"), _FakeDoc("location")],
    }

    monkeypatch.setattr(perf, "build_vector_store", lambda: object())
    monkeypatch.setattr(perf, "get_retriever", lambda vector_store, k: _FakeRetriever(fake_docs))

    result = perf.run_retriever_precision_recall_test(k=2, dataset=dataset)

    assert result["component"] == "retriever_quality"
    assert result["k"] == 2
    assert result["queries"] == 2
    assert result["avg_precision_at_k"] == 0.5
    assert result["avg_recall_at_k"] == 1.0


def test_suppress_noisy_loggers_sets_warning_level():
    perf.suppress_noisy_loggers(level=logging.WARNING)

    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("huggingface_hub").level == logging.WARNING
