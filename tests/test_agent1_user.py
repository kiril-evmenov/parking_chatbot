import json
import sqlite3
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import src.agent1_user as agent1_user


def _get_tool_func(agent, name):
    """Digs the raw (undecorated) function out of a compiled LangGraph agent's tool node."""
    return agent.nodes["tools"].bound.tools_by_name[name].func


def _insert_parking_space(db_path, space_id, spot_number, is_active=1):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(
        "INSERT INTO Parking_Spaces (space_id, spot_number, is_active) VALUES (?, ?, ?)",
        (space_id, spot_number, is_active),
    )
    conn.commit()
    conn.close()


def _insert_reservation(db_path, space_id, start_time, end_time):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(
        """INSERT INTO Reservations (first_name, last_name, space_id, car_number, start_time, end_time)
           VALUES ('Existing', 'User', ?, 'ZZ0000', ?, ?)""",
        (space_id, start_time, end_time),
    )
    conn.commit()
    conn.close()


def test_escalate_reservation_returns_json_echo_of_args():
    escalate_reservation = _get_tool_func(agent1_user.agent_1, "escalate_reservation")

    result = escalate_reservation(
        first_name="Jane", last_name="Doe", car_number="AA1234",
        start_time="2026-07-11 15:00:00", end_time="2026-07-11 20:00:00",
        space_id=7, spot_number="E1",
    )

    data = json.loads(result)
    assert data == {
        "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
        "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
        "space_id": 7, "spot_number": "E1",
    }


def test_check_spot_availability_returns_available_spot(tmp_sqlite_db):
    _insert_parking_space(tmp_sqlite_db, space_id=1, spot_number="Z1")
    check_spot_availability = _get_tool_func(agent1_user.agent_1, "check_spot_availability")

    result = check_spot_availability(
        start_time="2026-07-11 15:00:00", end_time="2026-07-11 20:00:00", zone_letter="Z"
    )

    data = json.loads(result)
    assert data == {"status": "available", "space_id": 1, "spot_number": "Z1"}


def test_check_spot_availability_returns_full_when_time_overlaps(tmp_sqlite_db):
    _insert_parking_space(tmp_sqlite_db, space_id=1, spot_number="Z1")
    _insert_reservation(tmp_sqlite_db, space_id=1, start_time="2026-07-11 14:00:00", end_time="2026-07-11 21:00:00")
    check_spot_availability = _get_tool_func(agent1_user.agent_1, "check_spot_availability")

    result = check_spot_availability(
        start_time="2026-07-11 15:00:00", end_time="2026-07-11 20:00:00", zone_letter="Z"
    )

    data = json.loads(result)
    assert data["status"] == "full"


def test_check_spot_availability_returns_error_on_db_failure(monkeypatch):
    def broken_connect(*args, **kwargs):
        raise sqlite3.OperationalError("cannot open database")

    monkeypatch.setattr(agent1_user.sqlite3, "connect", broken_connect)
    check_spot_availability = _get_tool_func(agent1_user.agent_1, "check_spot_availability")

    result = check_spot_availability(
        start_time="2026-07-11 15:00:00", end_time="2026-07-11 20:00:00", zone_letter="Z"
    )

    data = json.loads(result)
    assert data["status"] == "error"
    assert "cannot open database" in data["message"]


@pytest.mark.asyncio
async def test_user_interaction_node_handles_approved_admin_decision(monkeypatch):
    fake_response = AIMessage(content="Great news, your reservation is approved!")
    monkeypatch.setattr(agent1_user.llm, "ainvoke", AsyncMock(return_value=fake_response))

    state = {
        "messages": [HumanMessage(content="Please book me a spot", id="msg-1")],
        "admin_decision": "APPROVED",
        "reservation_data": {
            "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
            "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
            "spot_number": "E1",
        },
        "user_profile": {},
    }

    result = await agent1_user.user_interaction_node(state)

    assert result["admin_decision"] is None
    assert result["reservation_data"] is None
    assert result["user_profile"]["first_name"] == "Jane"
    assert result["user_profile"]["last_name"] == "Doe"
    assert result["user_profile"]["car_number"] == "AA1234"
    assert "last_start" not in result["user_profile"]
    assert result["messages"][-1] is fake_response


@pytest.mark.asyncio
async def test_user_interaction_node_handles_refused_admin_decision(monkeypatch):
    fake_response = AIMessage(content="Sorry, your reservation was refused.")
    monkeypatch.setattr(agent1_user.llm, "ainvoke", AsyncMock(return_value=fake_response))

    state = {
        "messages": [HumanMessage(content="Please book me a spot", id="msg-1")],
        "admin_decision": "REFUSED",
        "reservation_data": {
            "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
            "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
        },
        "user_profile": {},
    }

    result = await agent1_user.user_interaction_node(state)

    assert result["user_profile"]["first_name"] == "Jane"
    assert result["user_profile"]["car_number"] == "AA1234"
    assert "last_start" not in result["user_profile"]


@pytest.mark.asyncio
async def test_user_interaction_node_extracts_reservation_data_from_tool_call(monkeypatch):
    incoming_message = HumanMessage(content="Book me a spot", id="msg-1")
    tool_call_args = {
        "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
        "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
        "space_id": 1, "spot_number": "E1",
    }
    ai_message_with_tool_call = AIMessage(
        content="",
        tool_calls=[{"name": "escalate_reservation", "args": tool_call_args, "id": "call_1"}],
    )
    new_messages = [incoming_message, ai_message_with_tool_call]

    monkeypatch.setattr(
        agent1_user, "agent_1", MagicMock(ainvoke=AsyncMock(return_value={"messages": new_messages}))
    )

    state = {"messages": [incoming_message], "admin_decision": None}

    result = await agent1_user.user_interaction_node(state)

    assert result["reservation_data"] == tool_call_args
    assert result["messages"] == [ai_message_with_tool_call]


@pytest.mark.asyncio
async def test_user_interaction_node_without_escalation_returns_only_messages(monkeypatch):
    incoming_message = HumanMessage(content="What are your prices?", id="msg-1")
    ai_reply = AIMessage(content="Our prices are listed on our website.")
    new_messages = [incoming_message, ai_reply]

    monkeypatch.setattr(
        agent1_user, "agent_1", MagicMock(ainvoke=AsyncMock(return_value={"messages": new_messages}))
    )

    state = {"messages": [incoming_message], "admin_decision": None}

    result = await agent1_user.user_interaction_node(state)

    assert "reservation_data" not in result
    assert result["messages"] == [ai_reply]
