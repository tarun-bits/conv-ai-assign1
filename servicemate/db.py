"""SQLite stores for rentals, conversation state and memory.

Conversation state lives in this database, outside the model context.
A later session is a new process that opens the same file.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    phone TEXT NOT NULL,
    license_valid_until TEXT NOT NULL,
    home_city TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cars (
    car_id TEXT PRIMARY KEY,
    location TEXT NOT NULL,
    car_class TEXT NOT NULL,
    model_name TEXT NOT NULL,
    daily_rate_inr INTEGER NOT NULL,
    quote_blocked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    car_id TEXT NOT NULL,
    pickup_date TEXT NOT NULL,
    return_date TEXT NOT NULL,
    status TEXT NOT NULL,
    total_inr INTEGER NOT NULL,
    confirmation_token TEXT NOT NULL UNIQUE,
    fingerprint TEXT NOT NULL,
    created_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    session_date TEXT NOT NULL,
    state_json TEXT NOT NULL,
    resumed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    turn_index INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS semantic_memory (
    customer_id TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    fact_value TEXT NOT NULL,
    updated_on TEXT NOT NULL,
    PRIMARY KEY (customer_id, fact_key)
);
CREATE TABLE IF NOT EXISTS episodic_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    event_date TEXT NOT NULL,
    entity_id TEXT,
    fact_key TEXT
);
CREATE TABLE IF NOT EXISTS memory_tombstones (
    customer_id TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    forgotten_on TEXT NOT NULL,
    value_hash TEXT,
    PRIMARY KEY (customer_id, fact_key)
);
"""

CUSTOMERS = [
    ("CUST1001", "Asha Iyer", "9000000001", "2028-01-01", "Bengaluru"),
    ("CUST1002", "Rohan Das", "9000000002", "2025-06-01", "Delhi"),
    ("CUST1003", "Neel Kapoor", "9000000003", "2028-06-01", "Mumbai"),
    ("CUST1004", "Lata Shah", "9000000004", "2027-12-01", "Hyderabad"),
]

CARS = [
    ("CAR-BLR-E1", "Bengaluru", "economy", "Swift", 1800, 0),
    ("CAR-BLR-D1", "Bengaluru", "sedan", "City", 3000, 0),
    ("CAR-BLR-S1", "Bengaluru", "suv", "Brezza", 4000, 1),
    ("CAR-BLR-S2", "Bengaluru", "suv", "Creta", 4600, 0),
    ("CAR-BLR-L1", "Bengaluru", "luxury", "Audi-A4", 9000, 0),
    ("CAR-DEL-E1", "Delhi", "economy", "Alto", 1900, 0),
    ("CAR-DEL-S1", "Delhi", "suv", "Scorpio", 4700, 0),
    ("CAR-MUM-S1", "Mumbai", "suv", "XUV700", 5000, 0),
    ("CAR-HYD-D1", "Hyderabad", "sedan", "Verna", 3100, 0),
]


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")

    def close(self) -> None:
        self.conn.close()

    def migrate(self) -> None:
        self.conn.executescript(SCHEMA)
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(memory_tombstones)")}
        if "value_hash" not in columns:
            # Older databases: add the hash column used to block a forgotten value.
            self.conn.execute("ALTER TABLE memory_tombstones ADD COLUMN value_hash TEXT")
        self.conn.commit()

    def seed(self) -> None:
        self.conn.executemany(
            "INSERT OR IGNORE INTO customers VALUES (?,?,?,?,?)",
            CUSTOMERS,
        )
        self.conn.executemany(
            "INSERT OR IGNORE INTO cars VALUES (?,?,?,?,?,?)",
            CARS,
        )
        self.conn.execute(
            """
            INSERT OR IGNORE INTO reservations VALUES
            ('RES3000','CUST1001','CAR-BLR-E1','2026-11-02','2026-11-04',
             'completed',3600,'seed-tok-3000','CUST1001|CAR-BLR-E1|2026-11-02|2026-11-04','2026-11-02')
            """
        )
        self.conn.execute(
            """
            INSERT OR IGNORE INTO reservations VALUES
            ('RES3001','CUST1003','CAR-MUM-S1','2026-12-15','2026-12-18',
             'confirmed',15000,'seed-tok-3001','CUST1003|CAR-MUM-S1|2026-12-15|2026-12-18','2026-12-01')
            """
        )
        self.conn.execute(
            """
            INSERT OR IGNORE INTO reservations VALUES
            ('RES3002','CUST1004','CAR-BLR-D1','2026-12-20','2026-12-22',
             'confirmed',6000,'seed-tok-3002','CUST1004|CAR-BLR-D1|2026-12-20|2026-12-22','2026-12-01')
            """
        )
        self.conn.execute(
            """
            INSERT OR IGNORE INTO reservations VALUES
            ('RES3004','CUST1001','CAR-HYD-D1','2027-01-05','2027-01-08',
             'confirmed',9300,'seed-tok-3004','CUST1001|CAR-HYD-D1|2027-01-05|2027-01-08','2026-12-01')
            """
        )
        existing = self.conn.execute(
            "SELECT 1 FROM episodic_memory WHERE entity_id='RES3000'"
        ).fetchone()
        if existing is None:
            self.conn.execute(
                """
                INSERT INTO episodic_memory
                (customer_id, event_type, summary, event_date, entity_id, fact_key)
                VALUES ('CUST1001','reservation_completed',
                        'reservation RES3000 completed, economy, Bengaluru, 2026-11-02 to 2026-11-04',
                        '2026-11-04','RES3000', NULL)
                """
            )
        self.conn.commit()

    def names(self) -> list[str]:
        rows = self.conn.execute("SELECT display_name FROM customers").fetchall()
        return [row["display_name"] for row in rows]

    def customer(self, customer_id: str):
        return self.conn.execute(
            "SELECT * FROM customers WHERE customer_id=?",
            (customer_id,),
        ).fetchone()

    def car(self, car_id: str):
        return self.conn.execute("SELECT * FROM cars WHERE car_id=?", (car_id,)).fetchone()

    def next_reservation_id(self) -> str:
        row = self.conn.execute(
            "SELECT reservation_id FROM reservations WHERE reservation_id LIKE 'RES4%'"
        ).fetchall()
        nums = []
        for item in row:
            tail = item["reservation_id"][3:]
            if tail.isdigit():
                nums.append(int(tail))
        nxt = max(nums or [4000]) + 1
        return f"RES{nxt}"

    def load_state(self, session_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT state_json FROM sessions WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["state_json"])

    def save_state(self, state: dict, *, resumed: bool) -> None:
        self.conn.execute(
            """
            INSERT INTO sessions (session_id, customer_id, session_date, state_json, resumed)
            VALUES (?,?,?,?,?)
            ON CONFLICT(session_id) DO UPDATE SET
                state_json=excluded.state_json,
                resumed=excluded.resumed
            """,
            (
                state["session_id"],
                state["customer_id"],
                state["session_date"],
                json.dumps(state, ensure_ascii=True),
                1 if resumed else 0,
            ),
        )
        self.conn.commit()

    def add_message(self, session_id: str, role: str, content: str, turn_index: int) -> None:
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content, turn_index) VALUES (?,?,?,?)",
            (session_id, role, content, turn_index),
        )
        self.conn.commit()

    def messages(self, session_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content, turn_index FROM messages WHERE session_id=? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def clear_session(self, session_id: str) -> None:
        """Drop this conversation's transcript and dialogue state.

        Reservations and long-term memory for the customer stay.
        """
        self.conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        self.conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
        self.conn.commit()

    def scrub_messages(self, customer_id: str, needle: str, only_if_any: tuple[str, ...] = ()) -> int:
        """Replace `needle` with [forgotten] in this customer's messages.

        With `only_if_any`, only messages that also contain one of those words
        are changed (for a preference: messages that stated the preference).
        """
        if not needle:
            return 0
        sessions = self.conn.execute(
            "SELECT session_id FROM sessions WHERE customer_id=?",
            (customer_id,),
        ).fetchall()
        changed = 0
        for session in sessions:
            rows = self.conn.execute(
                "SELECT id, content FROM messages WHERE session_id=?",
                (session["session_id"],),
            ).fetchall()
            for row in rows:
                lines = row["content"].split("\n")
                for index, line in enumerate(lines):
                    lowered = line.lower()
                    if only_if_any and not any(word in lowered for word in only_if_any):
                        continue
                    lines[index] = re.sub(re.escape(needle), "[forgotten]", line, flags=re.IGNORECASE)
                updated = "\n".join(lines)
                if updated != row["content"]:
                    self.conn.execute(
                        "UPDATE messages SET content=? WHERE id=?",
                        (updated, row["id"]),
                    )
                    changed += 1
        self.conn.commit()
        return changed


def open_database(path: str | Path, *, reset: bool = False) -> Database:
    target = Path(path)
    if reset and str(target) != ":memory:" and target.exists():
        target.unlink()
    db = Database(target)
    db.migrate()
    db.seed()
    return db


def parse_date(value: str) -> date:
    return date.fromisoformat(value)
