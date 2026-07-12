from unittest.mock import AsyncMock, MagicMock

import pytest

import src.tgbot as tgbot


async def _empty_async_gen(*args, **kwargs):
    if False:  # pragma: no cover - makes this an async generator with no items
        yield


@pytest.mark.asyncio
async def test_command_start_handler_greets_user_by_first_name():
    message = MagicMock()
    message.from_user.first_name = "Jane"
    message.answer = AsyncMock()

    await tgbot.command_start_handler(message)

    message.answer.assert_awaited_once()
    (text,), _ = message.answer.call_args
    assert "Jane" in text
    assert "Central Park Garage" in text


@pytest.mark.asyncio
async def test_chat_handler_short_circuits_when_pending_admin_review(monkeypatch):
    fake_state = MagicMock()
    fake_state.next = ("db_recording",)

    fake_app = MagicMock()
    fake_app.aget_state = AsyncMock(return_value=fake_state)
    fake_app.astream = MagicMock(side_effect=AssertionError("astream should not be called"))
    monkeypatch.setattr(tgbot, "app", fake_app)

    message = MagicMock()
    message.chat.id = 12345
    message.text = "Hello"
    message.answer = AsyncMock()

    await tgbot.chat_handler(message)

    message.answer.assert_awaited_once()
    (text,), _ = message.answer.call_args
    assert "administrator" in text.lower()
    fake_app.astream.assert_not_called()


@pytest.mark.asyncio
async def test_chat_handler_streams_ai_reply_when_not_paused(monkeypatch):
    fake_state = MagicMock()
    fake_state.next = ()

    async def fake_astream(*args, **kwargs):
        yield {"user_interaction": {"messages": [MagicMock(content="Hi there!")]}}

    fake_app = MagicMock()
    fake_app.aget_state = AsyncMock(return_value=fake_state)
    fake_app.astream = fake_astream
    monkeypatch.setattr(tgbot, "app", fake_app)

    message = MagicMock()
    message.chat.id = 54321
    message.text = "Book me a spot"
    message.answer = AsyncMock()

    await tgbot.chat_handler(message)

    message.answer.assert_awaited_once_with("Hi there!")


@pytest.mark.asyncio
async def test_admin_decision_handler_approves_and_updates_state(monkeypatch):
    fake_app = MagicMock()
    fake_app.aupdate_state = AsyncMock()
    fake_app.astream = _empty_async_gen
    monkeypatch.setattr(tgbot, "app", fake_app)
    monkeypatch.setattr(tgbot, "bot", MagicMock(send_message=AsyncMock()))

    callback_query = MagicMock()
    callback_query.data = "admin_approve_12345"
    callback_query.message.html_text = "New reservation request"
    callback_query.message.edit_text = AsyncMock()
    callback_query.from_user.username = "admin_bob"
    callback_query.answer = AsyncMock()

    await tgbot.admin_decision_handler(callback_query)

    fake_app.aupdate_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "12345"}}, {"admin_decision": "APPROVED"}
    )
    callback_query.message.edit_text.assert_awaited_once()
    (edited_text,), edited_kwargs = callback_query.message.edit_text.call_args
    assert "APPROVED" in edited_text
    assert "admin_bob" in edited_text
    callback_query.answer.assert_awaited_once()


@pytest.mark.asyncio
async def test_admin_decision_handler_refuses_reservation(monkeypatch):
    fake_app = MagicMock()
    fake_app.aupdate_state = AsyncMock()
    fake_app.astream = _empty_async_gen
    monkeypatch.setattr(tgbot, "app", fake_app)
    monkeypatch.setattr(tgbot, "bot", MagicMock(send_message=AsyncMock()))

    callback_query = MagicMock()
    callback_query.data = "admin_refuse_67890"
    callback_query.message.html_text = "New reservation request"
    callback_query.message.edit_text = AsyncMock()
    callback_query.from_user.username = "admin_bob"
    callback_query.answer = AsyncMock()

    await tgbot.admin_decision_handler(callback_query)

    fake_app.aupdate_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "67890"}}, {"admin_decision": "REFUSED"}
    )
    (edited_text,), _ = callback_query.message.edit_text.call_args
    assert "REFUSED" in edited_text
