import sqlite3
from unittest.mock import AsyncMock, MagicMock

import pytest

import src.node3_writing as node3_writing


class _AsyncContextManager:
    """Minimal async context manager helper for mocking `async with X() as y`."""

    def __init__(self, return_value):
        self._return_value = return_value

    async def __aenter__(self):
        return self._return_value

    async def __aexit__(self, *exc_info):
        return False


def _insert_parking_space(db_path, space_id=1, spot_number="E1"):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(
        "INSERT INTO Parking_Spaces (space_id, spot_number, is_active) VALUES (?, ?, 1)",
        (space_id, spot_number),
    )
    conn.commit()
    conn.close()


def test_save_reservation_to_sqlite_success(tmp_sqlite_db):
    _insert_parking_space(tmp_sqlite_db, space_id=1, spot_number="E1")

    res_data = {
        "first_name": "Jane",
        "last_name": "Doe",
        "space_id": 1,
        "car_number": "AA1234",
        "start_time": "2026-07-11 15:00:00",
        "end_time": "2026-07-11 20:00:00",
    }

    result = node3_writing.save_reservation_to_sqlite(res_data)

    assert result == "Database insertion successful."

    conn = sqlite3.connect(tmp_sqlite_db)
    row = conn.execute("SELECT first_name, last_name, car_number FROM Reservations").fetchone()
    conn.close()
    assert row == ("Jane", "Doe", "AA1234")


def test_save_reservation_to_sqlite_returns_error_message_on_failure(monkeypatch):
    def broken_connect(*args, **kwargs):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(node3_writing.sqlite3, "connect", broken_connect)

    result = node3_writing.save_reservation_to_sqlite({"first_name": "Jane"})

    assert result.startswith("Failed to insert into database:")


@pytest.mark.asyncio
async def test_db_recording_node_approved_calls_mcp_and_sqlite(monkeypatch):
    session_mock = MagicMock()
    session_mock.initialize = AsyncMock()
    session_mock.call_tool = AsyncMock(return_value=MagicMock(content="ok"))

    monkeypatch.setattr(
        node3_writing, "stdio_client", lambda params: _AsyncContextManager((MagicMock(), MagicMock()))
    )
    monkeypatch.setattr(
        node3_writing, "ClientSession", lambda read, write: _AsyncContextManager(session_mock)
    )
    save_mock = MagicMock(return_value="Database insertion successful.")
    monkeypatch.setattr(node3_writing, "save_reservation_to_sqlite", save_mock)

    state = {
        "admin_decision": "APPROVED",
        "reservation_data": {
            "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
            "spot_number": "E1", "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
        },
    }

    result = await node3_writing.db_recording_node(state)

    assert result == {}
    session_mock.call_tool.assert_awaited_once()
    args, kwargs = session_mock.call_tool.call_args
    assert args[0] == "write_reservation_to_file"
    assert kwargs["arguments"]["first_name"] == "Jane"
    save_mock.assert_called_once_with(state["reservation_data"])


@pytest.mark.asyncio
async def test_db_recording_node_refused_skips_mcp_and_sqlite(monkeypatch):
    stdio_client_mock = MagicMock()
    save_mock = MagicMock()
    monkeypatch.setattr(node3_writing, "stdio_client", stdio_client_mock)
    monkeypatch.setattr(node3_writing, "save_reservation_to_sqlite", save_mock)

    state = {
        "admin_decision": "REFUSED",
        "reservation_data": {"first_name": "Jane"},
    }

    result = await node3_writing.db_recording_node(state)

    assert result == {}
    stdio_client_mock.assert_not_called()
    save_mock.assert_not_called()


@pytest.mark.asyncio
async def test_db_recording_node_missing_reservation_data_is_noop(monkeypatch):
    stdio_client_mock = MagicMock()
    save_mock = MagicMock()
    monkeypatch.setattr(node3_writing, "stdio_client", stdio_client_mock)
    monkeypatch.setattr(node3_writing, "save_reservation_to_sqlite", save_mock)

    state = {"admin_decision": "APPROVED", "reservation_data": None}

    result = await node3_writing.db_recording_node(state)

    assert result == {}
    stdio_client_mock.assert_not_called()
    save_mock.assert_not_called()
