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
        space_id INTEGER NOT NULL,
        car_number TEXT NOT NULL,
        start_time DATETIME NOT NULL,
        end_time DATETIME NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (space_id) REFERENCES Parking_Spaces (space_id) ON DELETE CASCADE
    )
    ''')

    conn.commit()
    conn.close()
    
    print("Database 'parking_bot.db' created successfully with all tables!")

def seed_database():
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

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

    print(f"Inserted {cursor.rowcount} new parking spaces ({len(spots)} total defined).")

    # Commit and close
    conn.commit()
    conn.close()
    print("Database seeding complete!")

def initialize_database():

    create_database()
    seed_database()

if __name__ == "__main__":
    initialize_database()


