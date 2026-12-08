"""
SQLite storage for the banana leaf scan history.

The database file (scan_history.db) is created next to this script the first
time the dashboard runs, so history survives app restarts and new sessions.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "scan_history.db"

DISPLAY_COLUMNS = [
    "Time",
    "Photo",
    "Prediction",
    "Confidence %",
    "Diseased area %",
    "Severity",
    "Background removed",
]


@contextmanager
def _connect():
    """Open a connection, commit on success, and always close it."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create the scans table if it does not exist yet."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                photo TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                diseased_area REAL NOT NULL,
                severity TEXT NOT NULL,
                background_removed INTEGER NOT NULL DEFAULT 0
            )
            """
        )


def add_scan(
    photo: str,
    prediction: str,
    confidence: float,
    diseased_area: float,
    severity: str,
    background_removed: bool,
) -> None:
    """Insert one scan result."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO scans (
                scanned_at, photo, prediction, confidence,
                diseased_area, severity, background_removed
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                photo,
                prediction,
                round(confidence, 1),
                diseased_area,
                severity,
                int(background_removed),
            ),
        )


def get_history() -> pd.DataFrame:
    """Return all scans, newest first, as a display-ready DataFrame."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT scanned_at, photo, prediction, confidence,
                   diseased_area, severity, background_removed
            FROM scans
            ORDER BY id DESC
            """
        ).fetchall()

    records = [
        {
            "Time": row["scanned_at"],
            "Photo": row["photo"],
            "Prediction": row["prediction"],
            "Confidence %": row["confidence"],
            "Diseased area %": row["diseased_area"],
            "Severity": row["severity"],
            "Background removed": "Yes" if row["background_removed"] else "No",
        }
        for row in rows
    ]
    return pd.DataFrame(records, columns=DISPLAY_COLUMNS)


def clear_history() -> None:
    """Delete every saved scan."""
    with _connect() as conn:
        conn.execute("DELETE FROM scans")


def count_scans() -> int:
    """Number of scans saved in the database."""
    with _connect() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0])
