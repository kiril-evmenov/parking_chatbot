from unittest.mock import MagicMock

import main
import src.cli
import src.tgbot


def test_main_runs_tgbot_start_via_asyncio_run(monkeypatch):
    fake_coroutine = object()
    start_mock = MagicMock(return_value=fake_coroutine)
    run_mock = MagicMock()
    monkeypatch.setattr(main, "initialize_database", MagicMock())
    monkeypatch.setattr(main.sys, "argv", ["main.py"])
    monkeypatch.setattr(src.tgbot, "start", start_mock)
    monkeypatch.setattr(main.asyncio, "run", run_mock)

    main.main()

    start_mock.assert_called_once_with()
    run_mock.assert_called_once_with(fake_coroutine)


def test_main_runs_cli_start_when_cli_flag_passed(monkeypatch):
    fake_coroutine = object()
    start_cli_mock = MagicMock(return_value=fake_coroutine)
    run_mock = MagicMock()
    monkeypatch.setattr(main, "initialize_database", MagicMock())
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--cli"])
    monkeypatch.setattr(src.cli, "start_cli", start_cli_mock)
    monkeypatch.setattr(main.asyncio, "run", run_mock)

    main.main()

    start_cli_mock.assert_called_once_with()
    run_mock.assert_called_once_with(fake_coroutine)


def test_main_creates_and_seeds_database(monkeypatch):
    initialize_database_mock = MagicMock()
    monkeypatch.setattr(main, "initialize_database", initialize_database_mock)
    monkeypatch.setattr(main.sys, "argv", ["main.py"])
    monkeypatch.setattr(src.tgbot, "start", MagicMock(return_value=object()))
    monkeypatch.setattr(main.asyncio, "run", MagicMock())

    main.main()

    initialize_database_mock.assert_called_once_with()
