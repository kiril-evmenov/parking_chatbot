import sqlite3

import src.database as database


def test_create_database_creates_expected_tables(tmp_path, monkeypatch):
    db_path = str(tmp_path / "create_test.db")
    monkeypatch.setattr(database, "SQLITE_PATH", db_path)

    database.create_database()

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cursor.fetchall()}
    finally:
        conn.close()

    assert "Parking_Spaces" in tables
    assert "Reservations" in tables


def test_create_database_is_idempotent(tmp_path, monkeypatch):
    db_path = str(tmp_path / "idempotent_test.db")
    monkeypatch.setattr(database, "SQLITE_PATH", db_path)

    database.create_database()
    database.create_database()  # should not raise on second run

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        count = cursor.fetchone()[0]
    finally:
        conn.close()

    assert count == 2


def test_seed_database_inserts_expected_number_of_spots(tmp_path, monkeypatch):
    db_path = str(tmp_path / "seed_test.db")
    monkeypatch.setattr(database, "SQLITE_PATH", db_path)

    database.create_database()
    database.seed_database()

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM Parking_Spaces")
        total = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM Parking_Spaces WHERE spot_number LIKE 'DIS%'")
        disabled_total = cursor.fetchone()[0]
    finally:
        conn.close()

    # Zones A(80)+B(90)+C(90)+D(80)+E(70) = 410, plus 40 disabled spots = 450
    assert total == 450
    assert disabled_total == 40


def test_seed_database_is_idempotent_and_marks_spots_active(tmp_path, monkeypatch):
    db_path = str(tmp_path / "seed_idempotent_test.db")
    monkeypatch.setattr(database, "SQLITE_PATH", db_path)

    database.create_database()
    database.seed_database()
    database.seed_database()  # INSERT OR IGNORE must not duplicate rows

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM Parking_Spaces")
        total = cursor.fetchone()[0]

        cursor.execute("SELECT is_active FROM Parking_Spaces WHERE spot_number = 'A1'")
        is_active = cursor.fetchone()[0]
    finally:
        conn.close()

    assert total == 450
    assert is_active == 1
