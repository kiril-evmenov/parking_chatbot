from unittest.mock import MagicMock

import main


def test_main_runs_tgbot_start_via_asyncio_run(monkeypatch):
    fake_coroutine = object()
    start_mock = MagicMock(return_value=fake_coroutine)
    run_mock = MagicMock()
    monkeypatch.setattr(main, "start", start_mock)
    monkeypatch.setattr(main.asyncio, "run", run_mock)

    main.main()

    start_mock.assert_called_once_with()
    run_mock.assert_called_once_with(fake_coroutine)


def test_main_does_not_create_or_seed_database(monkeypatch):
    # create_database/seed_database calls are intentionally commented out in main();
    # this test guards against them being silently re-enabled.
    create_database_mock = MagicMock()
    seed_database_mock = MagicMock()
    monkeypatch.setattr(main, "create_database", create_database_mock)
    monkeypatch.setattr(main, "seed_database", seed_database_mock)
    monkeypatch.setattr(main, "start", MagicMock(return_value=object()))
    monkeypatch.setattr(main.asyncio, "run", MagicMock())

    main.main()

    create_database_mock.assert_not_called()
    seed_database_mock.assert_not_called()
