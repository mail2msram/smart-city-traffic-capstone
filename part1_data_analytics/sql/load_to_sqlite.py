"""Part 1 - Task 1.1: load the raw traffic CSV into a SQLite database.

Usage:
    python load_to_sqlite.py [path/to/Metro_Interstate_Traffic_Volume.csv]

Creates traffic.db next to this script with one table, `traffic`, holding the
raw rows exactly as supplied (no cleaning: that happens in Part 2).
"""
import csv
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE.parents[1] / "data" / "Metro_Interstate_Traffic_Volume.csv"
DB_PATH = HERE / "traffic.db"

SCHEMA = """
CREATE TABLE traffic (
    holiday             TEXT,
    temp                REAL,      -- Kelvin
    rain_1h             REAL,      -- mm in the hour
    snow_1h             REAL,      -- mm in the hour
    clouds_all          INTEGER,   -- % cloud cover
    weather_main        TEXT,
    weather_description TEXT,
    date_time           TEXT,      -- ISO 'YYYY-MM-DD HH:MM:SS'
    traffic_volume      INTEGER    -- vehicles in the hour, westbound I-94
);
"""


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    DB_PATH.unlink(missing_ok=True)

    with sqlite3.connect(DB_PATH) as con, open(csv_path, newline="", encoding="utf-8") as f:
        con.executescript(SCHEMA)
        reader = csv.DictReader(f)
        rows = [
            (
                r["holiday"],
                float(r["temp"]),
                float(r["rain_1h"]),
                float(r["snow_1h"]),
                int(r["clouds_all"]),
                r["weather_main"],
                r["weather_description"],
                r["date_time"],
                int(r["traffic_volume"]),
            )
            for r in reader
        ]
        con.executemany("INSERT INTO traffic VALUES (?,?,?,?,?,?,?,?,?)", rows)
        con.execute("CREATE INDEX idx_traffic_dt ON traffic(date_time)")

        loaded = con.execute("SELECT COUNT(*) FROM traffic").fetchone()[0]

    print(f"CSV rows read: {len(rows):,} | rows in SQLite: {loaded:,} | db: {DB_PATH}")
    if loaded != len(rows):
        sys.exit("Row count mismatch: load did not complete correctly")


if __name__ == "__main__":
    main()
