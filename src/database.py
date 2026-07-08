import sqlite3
from .config import SQLITE_PATH

def create_database():
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()

    cursor.execute("PRAGMA foreign_keys = ON;")

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS Parking_Spaces (
        space_id INTEGER PRIMARY KEY AUTOINCREMENT,
        spot_number TEXT UNIQUE NOT NULL,
        is_active BOOLEAN DEFAULT 1
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS Reservations (
        reservation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        space_id INTEGER,
        car_number TEXT NOT NULL,
        start_time DATETIME NOT NULL,
        end_time DATETIME NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        approval_time_in_s INTEGER NOT NULL,
        FOREIGN KEY (space_id) REFERENCES Parking_Spaces (space_id) ON DELETE SET NULL
    )
    ''')

    conn.commit()
    conn.close()
    
    print("Database 'parking_bot.db' created successfully with all tables!")

def seed_database():
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

    # ==========================================
    # 1. POPULATE PARKING SPACES (450 Total)
    # ==========================================
    spots = []
    
    # Dictionary mapping Zone prefix to capacity
    zone_capacities = {
        'A': 80,  # Ground Floor
        'B': 90,  # Floor 1
        'C': 90,  # Floor 2 (Compact)
        'D': 80,  # Floor 3 (SUV/Large)
        'E': 70   # Floor 4 (EV)
    }

    # Generate standard and EV spots
    for prefix, count in zone_capacities.items():
        for i in range(1, count + 1):
            spots.append((f"{prefix}{i}", 1)) # 1 means is_active = True

    # Generate disabled spaces
    for i in range(1, 41):
        spots.append((f"DIS{i}", 1))

    # Insert spaces (using OR IGNORE so it doesn't crash if run twice)
    cursor.executemany('''
        INSERT OR IGNORE INTO Parking_Spaces (spot_number, is_active)
        VALUES (?, ?)
    ''', spots)
    
    print(f"Inserted {len(spots)} parking spaces.")

    
    reservations = [
        # fname, lname, space_id, car_number, start_time, end_time, apprtime
        ('Alice', 'Smith', 1, 'KA-1234-BC', '2026-07-04 10:00:00', '2026-07-04 18:00:00', 30),
        ('Bob', 'Johnson', 171, 'KA-9999-XX', '2026-07-05 09:00:00', '2026-07-05 12:00:00', 60),
        ('Charlie', 'Davis', 341, 'EV-0001-YY', '2026-07-06 14:00:00', '2026-07-06 20:00:00', 90)
    ]

    # Clear old mock reservations just in case, then insert new ones
    cursor.execute("DELETE FROM Reservations")
    cursor.executemany('''
        INSERT INTO Reservations (user_id, space_id, car_number, start_time, end_time, status)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', reservations)
    
    print(f"Inserted {len(reservations)} mock reservations.")

    # Commit and close
    conn.commit()
    conn.close()
    print("Database seeding complete!")

if __name__ == "__main__":
    create_database()
    seed_database()


