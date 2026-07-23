from unittest.mock import AsyncMock, MagicMock

import pytest

import src.cli as cli


class _FakeCheckpointerCM:
    def __init__(self, checkpointer):
        self._checkpointer = checkpointer

    async def __aenter__(self):
        return self._checkpointer

    async def __aexit__(self, *exc):
        return False


def _state(next_nodes=()):
    state = MagicMock()
    state.next = next_nodes
    return state


async def _gen(items):
    for item in items:
        yield item


def _patch_workflow_plumbing(monkeypatch, fake_app):
    monkeypatch.setattr(cli, "build_workflow", MagicMock(return_value=fake_app))
    monkeypatch.setattr(
        cli.AsyncSqliteSaver,
        "from_conn_string",
        MagicMock(return_value=_FakeCheckpointerCM(MagicMock())),
    )


def _patch_inputs(monkeypatch, responses):
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=responses))


@pytest.mark.asyncio
async def test_start_cli_prints_bot_reply_then_exits(monkeypatch, capsys):
    fake_app = MagicMock()
    fake_app.aget_state = AsyncMock(return_value=_state())
    fake_app.astream = MagicMock(
        side_effect=[_gen([{"user_interaction": {"messages": [MagicMock(content="Hello there!")]}}])]
    )
    _patch_workflow_plumbing(monkeypatch, fake_app)
    _patch_inputs(monkeypatch, ["Hi", "exit"])

    await cli.start_cli()

    out = capsys.readouterr().out
    assert "Bot: Hello there!" in out
    assert "Goodbye!" in out
    fake_app.astream.assert_called_once()


@pytest.mark.asyncio
async def test_start_cli_approve_flow_updates_state_and_resumes(monkeypatch, capsys):
    fake_app = MagicMock()
    fake_app.aget_state = AsyncMock(
        side_effect=[_state(), _state(("db_recording",)), _state()]
    )
    fake_app.aupdate_state = AsyncMock()
    fake_app.astream = MagicMock(
        side_effect=[
            _gen([{"admin_approval": {}}]),
            _gen([{"user_interaction": {"messages": [MagicMock(content="Your reservation is approved!")]}}]),
        ]
    )
    _patch_workflow_plumbing(monkeypatch, fake_app)
    _patch_inputs(monkeypatch, ["Book a spot for Jane", "approve", "exit"])

    await cli.start_cli()

    fake_app.aupdate_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "cli-local"}}, {"admin_decision": "APPROVED"}
    )
    out = capsys.readouterr().out
    assert "Bot: Your reservation is approved!" in out


@pytest.mark.asyncio
async def test_start_cli_refuse_flow_updates_state_with_refused(monkeypatch, capsys):
    fake_app = MagicMock()
    fake_app.aget_state = AsyncMock(
        side_effect=[_state(), _state(("db_recording",)), _state()]
    )
    fake_app.aupdate_state = AsyncMock()
    fake_app.astream = MagicMock(
        side_effect=[
            _gen([{"admin_approval": {}}]),
            _gen([{"user_interaction": {"messages": [MagicMock(content="Your reservation was refused.")]}}]),
        ]
    )
    _patch_workflow_plumbing(monkeypatch, fake_app)
    _patch_inputs(monkeypatch, ["Book a spot for Jane", "no", "exit"])

    await cli.start_cli()

    fake_app.aupdate_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "cli-local"}}, {"admin_decision": "REFUSED"}
    )


@pytest.mark.asyncio
async def test_start_cli_reprompts_on_invalid_admin_decision(monkeypatch, capsys):
    fake_app = MagicMock()
    fake_app.aget_state = AsyncMock(
        side_effect=[_state(), _state(("db_recording",)), _state()]
    )
    fake_app.aupdate_state = AsyncMock()
    fake_app.astream = MagicMock(
        side_effect=[
            _gen([{"admin_approval": {}}]),
            _gen([{"user_interaction": {"messages": [MagicMock(content="Done!")]}}]),
        ]
    )
    _patch_workflow_plumbing(monkeypatch, fake_app)
    _patch_inputs(monkeypatch, ["Book a spot for Jane", "maybe", "approve", "exit"])

    await cli.start_cli()

    out = capsys.readouterr().out
    assert "Please type 'approve' or 'refuse'." in out
    fake_app.aupdate_state.assert_awaited_once_with(
        {"configurable": {"thread_id": "cli-local"}}, {"admin_decision": "APPROVED"}
    )


@pytest.mark.asyncio
async def test_start_cli_exits_immediately_on_quit(monkeypatch, capsys):
    fake_app = MagicMock()
    fake_app.aget_state = AsyncMock(return_value=_state())
    fake_app.astream = MagicMock(side_effect=AssertionError("astream should not be called"))
    _patch_workflow_plumbing(monkeypatch, fake_app)
    _patch_inputs(monkeypatch, ["quit"])

    await cli.start_cli()

    out = capsys.readouterr().out
    assert "Goodbye!" in out
    fake_app.astream.assert_not_called()
