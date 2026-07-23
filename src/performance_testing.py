import argparse
import asyncio
import contextlib
import io
import json
import logging
import math
import os
import sqlite3
import statistics
import time
from datetime import datetime, timedelta
from pathlib import Path

from .config import SQLITE_PATH
from .database import initialize_database
from .mcp_server import write_reservation_to_file
from .vector_store import build_vector_store, get_retriever, load_docs_and_get_retriever


DEFAULT_EVAL_DATASET = [
    {
        "query": "What are the parking prices?",
        "relevant_sources": {"pricing"},
    },
    {
        "query": "Where is the parking location?",
        "relevant_sources": {"location"},
    },
    {
        "query": "How do I make a reservation?",
        "relevant_sources": {"booking_process"},
    },
    {
        "query": "What rules should I follow?",
        "relevant_sources": {"rules_and_policies"},
    },
    {
        "query": "What general information do you have?",
        "relevant_sources": {"general_info"},
    },
]


def suppress_noisy_loggers(level: int = logging.WARNING) -> None:
    """Silence verbose network/model logs during benchmarking runs."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")

    for logger_name in (
        "httpx",
        "httpcore",
        "huggingface_hub",
        "huggingface_hub.utils._headers",
        "huggingface_hub.file_download",
        "sentence_transformers",
        "transformers",
    ):
        logger = logging.getLogger(logger_name)
        logger.setLevel(level)
        logger.propagate = False

    try:
        from transformers.utils import logging as transformers_logging

        transformers_logging.set_verbosity_error()
    except Exception:
        pass


def percentile(values: list[float], pct: float) -> float:
    """Return percentile value for a non-empty list using linear interpolation."""
    if not values:
        return 0.0

    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]

    rank = (len(ordered) - 1) * (pct / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)

    if lower == upper:
        return ordered[lower]

    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _latency_stats(latencies_ms: list[float]) -> dict:
    return {
        "count": len(latencies_ms),
        "avg_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "p99_ms": round(percentile(latencies_ms, 99), 2),
        "max_ms": round(max(latencies_ms), 2) if latencies_ms else 0.0,
    }


def _precision_recall_at_k(retrieved_sources: list[str], relevant_sources: set[str]) -> tuple[float, float]:
    if not retrieved_sources:
        return 0.0, 0.0

    # Source-level evaluation should not penalize duplicate hits from the same source.
    unique_retrieved_sources = list(dict.fromkeys(retrieved_sources))
    if not unique_retrieved_sources:
        return 0.0, 0.0

    relevant_retrieved = len(set(unique_retrieved_sources).intersection(relevant_sources))
    precision = relevant_retrieved / len(unique_retrieved_sources)
    recall = relevant_retrieved / max(len(relevant_sources), 1)
    return precision, recall


def run_retriever_precision_recall_test(k: int = 3, dataset: list[dict] | None = None) -> dict:
    """Evaluate retriever quality using simple Precision@K and Recall@K."""
    if dataset is None:
        dataset = DEFAULT_EVAL_DATASET

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        vector_store = build_vector_store()
        retriever = get_retriever(vector_store=vector_store, k=k)

    total_precision = 0.0
    total_recall = 0.0
    per_query = []

    for item in dataset:
        query = item["query"]
        relevant_sources = set(item["relevant_sources"])

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            docs = retriever.invoke(query)
        retrieved_sources = [doc.metadata.get("source", "") for doc in docs]
        unique_retrieved_sources = list(dict.fromkeys(retrieved_sources))

        precision, recall = _precision_recall_at_k(retrieved_sources, relevant_sources)
        total_precision += precision
        total_recall += recall

        per_query.append(
            {
                "query": query,
                "relevant_sources": sorted(relevant_sources),
                "retrieved_sources": retrieved_sources,
                "unique_retrieved_sources": unique_retrieved_sources,
                "precision_at_k": round(precision, 4),
                "recall_at_k": round(recall, 4),
            }
        )

    count = max(len(dataset), 1)
    return {
        "component": "retriever_quality",
        "k": k,
        "queries": len(dataset),
        "avg_precision_at_k": round(total_precision / count, 4),
        "avg_recall_at_k": round(total_recall / count, 4),
        "per_query": per_query,
    }


def run_retriever_performance_test(queries: list[str] | None = None) -> dict:
    """Measure retrieval latency over a small query set."""
    if queries is None:
        queries = [
            "What are the parking prices?",
            "Where is the parking located?",
            "How do I book a space?",
            "What are the rules and policies?",
            "Do you have EV spots?",
        ]

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        retriever = load_docs_and_get_retriever()

    latencies_ms: list[float] = []
    docs_returned = 0

    for query in queries:
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            docs = retriever.invoke(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        docs_returned += len(docs)

    return {
        "component": "retriever",
        "queries": len(queries),
        "documents_returned": docs_returned,
        **_latency_stats(latencies_ms),
    }


def run_mcp_write_performance_test(iterations: int = 20, output_path: str | None = None) -> dict:
    """Measure local MCP tool write latency by calling the tool directly."""
    import src.mcp_server as mcp_server

    log_path = Path(output_path or "data/perf_confirmed_reservations.txt")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    original_path = mcp_server.CONFIRMED_RESERVATIONS_PATH
    mcp_server.CONFIRMED_RESERVATIONS_PATH = str(log_path)

    latencies_ms: list[float] = []
    success_count = 0
    started = time.perf_counter()

    try:
        base_time = datetime.now()
        for i in range(iterations):
            start_time = (base_time + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
            end_time = (base_time + timedelta(hours=i + 1)).strftime("%Y-%m-%d %H:%M:%S")

            t0 = time.perf_counter()
            result = write_reservation_to_file(
                first_name="Perf",
                last_name=f"User{i}",
                car_number=f"PERF{i:04d}",
                spot_number=f"A{i % 20 + 1}",
                start_time=start_time,
                end_time=end_time,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            if result.startswith("Success:"):
                success_count += 1

    finally:
        mcp_server.CONFIRMED_RESERVATIONS_PATH = original_path

    total_seconds = max(time.perf_counter() - started, 1e-9)
    throughput = round(success_count / total_seconds, 2)

    return {
        "component": "mcp_write",
        "iterations": iterations,
        "success_count": success_count,
        "throughput_writes_per_sec": throughput,
        "output_path": str(log_path),
        **_latency_stats(latencies_ms),
    }


def _check_spot_availability_once(start_time: str, end_time: str, zone_letter: str) -> bool:
    conn = sqlite3.connect(SQLITE_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT space_id
            FROM Parking_Spaces
            WHERE is_active = 1 AND spot_number LIKE ?
            AND space_id NOT IN (
                SELECT space_id FROM Reservations
                WHERE (start_time < ? AND end_time > ?)
                AND space_id IS NOT NULL
            )
            LIMIT 1
            """,
            (f"{zone_letter}%", end_time, start_time),
        )
        return cursor.fetchone() is not None
    finally:
        conn.close()


async def run_sqlite_load_test(concurrency: int = 10, requests_per_worker: int = 20) -> dict:
    """Run a simple concurrent read load test against availability queries."""
    initialize_database()

    latencies_ms: list[float] = []
    success_count = 0
    fail_count = 0
    lock = asyncio.Lock()

    async def worker(worker_idx: int):
        nonlocal success_count, fail_count

        zone_cycle = ["A", "B", "C", "D", "E"]
        for j in range(requests_per_worker):
            zone = zone_cycle[(worker_idx + j) % len(zone_cycle)]
            start_time = "2026-08-01 10:00:00"
            end_time = "2026-08-01 11:00:00"

            t0 = time.perf_counter()
            ok = await asyncio.to_thread(
                _check_spot_availability_once,
                start_time,
                end_time,
                zone,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            async with lock:
                latencies_ms.append(elapsed_ms)
                if ok:
                    success_count += 1
                else:
                    fail_count += 1

    started = time.perf_counter()
    await asyncio.gather(*[worker(i) for i in range(concurrency)])
    total_seconds = max(time.perf_counter() - started, 1e-9)

    total_requests = concurrency * requests_per_worker
    throughput = round(total_requests / total_seconds, 2)

    return {
        "component": "sqlite_load",
        "concurrency": concurrency,
        "requests_per_worker": requests_per_worker,
        "total_requests": total_requests,
        "success_count": success_count,
        "fail_count": fail_count,
        "throughput_requests_per_sec": throughput,
        **_latency_stats(latencies_ms),
    }


def run_suite(mode: str, concurrency: int, requests_per_worker: int, writes: int) -> dict:
    report = {
        "mode": mode,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "results": [],
    }

    if mode in {"perf", "all"}:
        report["results"].append(run_retriever_precision_recall_test(k=3))
        report["results"].append(run_retriever_performance_test())
        report["results"].append(run_mcp_write_performance_test(iterations=writes))

    if mode in {"load", "all"}:
        sqlite_result = asyncio.run(
            run_sqlite_load_test(concurrency=concurrency, requests_per_worker=requests_per_worker)
        )
        report["results"].append(sqlite_result)

    return report


def main() -> None:
    suppress_noisy_loggers()

    parser = argparse.ArgumentParser(description="Simple performance and load tests for parking chatbot")
    parser.add_argument("--mode", choices=["perf", "load", "all"], default="all")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests-per-worker", type=int, default=20)
    parser.add_argument("--writes", type=int, default=20)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    report = run_suite(
        mode=args.mode,
        concurrency=args.concurrency,
        requests_per_worker=args.requests_per_worker,
        writes=args.writes,
    )

    payload = json.dumps(report, indent=2)
    print(payload)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()