import src.mcp_server as mcp_server


def test_write_reservation_to_file_success(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    result = mcp_server.write_reservation_to_file(
        first_name="Jane",
        last_name="Doe",
        car_number="AA1234",
        spot_number="E1",
        start_time="2026-07-11 15:00:00",
        end_time="2026-07-11 20:00:00",
    )

    assert result == "Success: Reservation for Jane Doe logged to file."

    log_file = tmp_path / "data" / "confirmed_reservations.txt"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "Jane Doe | AA1234 | Spot: E1 | 2026-07-11 15:00:00 to 2026-07-11 20:00:00 |" in content


def test_write_reservation_to_file_appends_multiple_entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    mcp_server.write_reservation_to_file(
        first_name="Jane", last_name="Doe", car_number="AA1234",
        spot_number="E1", start_time="2026-07-11 15:00:00", end_time="2026-07-11 20:00:00",
    )
    mcp_server.write_reservation_to_file(
        first_name="John", last_name="Smith", car_number="BB5678",
        spot_number="A1", start_time="2026-07-12 09:00:00", end_time="2026-07-12 11:00:00",
    )

    lines = (tmp_path / "data" / "confirmed_reservations.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "Jane Doe" in lines[0]
    assert "John Smith" in lines[1]


def test_write_reservation_to_file_handles_missing_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    result = mcp_server.write_reservation_to_file(
        first_name="", last_name="", car_number="CC0000",
        spot_number="B2", start_time="2026-07-11 08:00:00", end_time="2026-07-11 09:00:00",
    )

    assert "Unknown User" in result
    content = (tmp_path / "data" / "confirmed_reservations.txt").read_text(encoding="utf-8")
    assert "Unknown User | CC0000" in content


def test_write_reservation_to_file_returns_error_message_on_failure(monkeypatch):
    def broken_open(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("builtins.open", broken_open)

    result = mcp_server.write_reservation_to_file(
        first_name="Jane", last_name="Doe", car_number="AA1234",
        spot_number="E1", start_time="2026-07-11 15:00:00", end_time="2026-07-11 20:00:00",
    )

    assert result.startswith("Error writing to file:")
