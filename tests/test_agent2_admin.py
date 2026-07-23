from unittest.mock import AsyncMock

import pytest

import src.agent2_admin as agent2_admin


@pytest.mark.asyncio
async def test_admin_approval_node_sends_message_with_reservation_details(monkeypatch):
    bot_mock = AsyncMock()
    monkeypatch.setattr(agent2_admin, "telegram_bot_instance", bot_mock)

    state = {
        "reservation_data": {
            "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
            "spot_number": "E1", "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
        }
    }
    config = {"configurable": {"thread_id": "12345"}}

    result = await agent2_admin.admin_approval_node(state, config)

    assert result == {}
    bot_mock.send_message.assert_awaited_once()
    _, kwargs = bot_mock.send_message.call_args
    assert "Jane Doe" in kwargs["text"]
    assert "AA1234" in kwargs["text"]
    assert "E1" in kwargs["text"]
    assert kwargs["parse_mode"] == "HTML"


@pytest.mark.asyncio
async def test_admin_approval_node_builds_approve_and_refuse_callbacks(monkeypatch):
    bot_mock = AsyncMock()
    monkeypatch.setattr(agent2_admin, "telegram_bot_instance", bot_mock)

    state = {
        "reservation_data": {
            "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
            "spot_number": "E1", "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
        }
    }
    config = {"configurable": {"thread_id": "98765"}}

    await agent2_admin.admin_approval_node(state, config)

    _, kwargs = bot_mock.send_message.call_args
    keyboard = kwargs["reply_markup"]
    callback_data = [button.callback_data for row in keyboard.inline_keyboard for button in row]
    assert "admin_approve_98765" in callback_data
    assert "admin_refuse_98765" in callback_data


@pytest.mark.asyncio
async def test_admin_approval_node_prints_to_console_when_bot_instance_is_none(monkeypatch, capsys):
    monkeypatch.setattr(agent2_admin, "telegram_bot_instance", None)

    state = {
        "reservation_data": {
            "first_name": "Jane", "last_name": "Doe", "car_number": "AA1234",
            "spot_number": "E1", "start_time": "2026-07-11 15:00:00", "end_time": "2026-07-11 20:00:00",
        }
    }
    config = {"configurable": {"thread_id": "111"}}

    result = await agent2_admin.admin_approval_node(state, config)

    assert result == {}
    captured = capsys.readouterr()
    assert "Jane Doe" in captured.out
    assert "AA1234" in captured.out
    assert "E1" in captured.out
    assert "<b>" not in captured.out
