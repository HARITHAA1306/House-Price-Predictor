"""
database.py
------------
All SQLite access for the House Price Prediction System lives here so
app.py never writes raw SQL directly. Written with plain sqlite3 + SQL
that is standard enough to port to PostgreSQL later (see README.md).
"""

import sqlite3
import os
from contextlib import contextmanager

DB_PATH = os.environ.get("DATABASE_PATH", "predictions.db")


@contextmanager
def get_connection():
    """Context-managed SQLite connection so every caller closes it properly."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create the prediction_history table if it doesn't already exist."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                area REAL NOT NULL,
                bedrooms INTEGER NOT NULL,
                bathrooms INTEGER NOT NULL,
                floors INTEGER NOT NULL,
                parking INTEGER NOT NULL,
                house_age INTEGER NOT NULL,
                location TEXT NOT NULL,
                predicted_price REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)


def add_prediction(area, bedrooms, bathrooms, floors, parking, house_age,
                    location, predicted_price):
    """Insert one prediction record and return its new id."""
    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO prediction_history
                (area, bedrooms, bathrooms, floors, parking, house_age, location, predicted_price)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (area, bedrooms, bathrooms, floors, parking, house_age, location, predicted_price))
        return cursor.lastrowid


def get_history(search_location=None, sort_order="DESC"):
    """
    Fetch prediction history rows.
    search_location: optional substring filter on the location column.
    sort_order: 'ASC' or 'DESC' by created_at.
    """
    sort_order = "ASC" if str(sort_order).upper() == "ASC" else "DESC"
    query = "SELECT * FROM prediction_history"
    params = ()

    if search_location:
        query += " WHERE location LIKE ?"
        params = (f"%{search_location}%",)

    query += f" ORDER BY created_at {sort_order}"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def delete_prediction(record_id):
    """Delete a single prediction record by id."""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE id = ?", (record_id,)
        )
        return cursor.rowcount > 0


def clear_history():
    """Delete ALL prediction history records."""
    with get_connection() as conn:
        conn.execute("DELETE FROM prediction_history")


def get_dashboard_stats():
    """Compute the aggregate stats shown on the /dashboard page."""
    with get_connection() as conn:
        total = conn.execute(
            "SELECT COUNT(*) AS c FROM prediction_history"
        ).fetchone()["c"]

        if total == 0:
            return {
                "total_predictions": 0,
                "average_price": 0,
                "highest_price": 0,
                "lowest_price": 0,
                "most_searched_location": None,
                "location_counts": [],
            }

        agg = conn.execute("""
            SELECT AVG(predicted_price) AS avg_price,
                   MAX(predicted_price) AS max_price,
                   MIN(predicted_price) AS min_price
            FROM prediction_history
        """).fetchone()

        top_location_row = conn.execute("""
            SELECT location, COUNT(*) AS cnt
            FROM prediction_history
            GROUP BY location
            ORDER BY cnt DESC
            LIMIT 1
        """).fetchone()

        location_counts = conn.execute("""
            SELECT location, COUNT(*) AS cnt
            FROM prediction_history
            GROUP BY location
            ORDER BY cnt DESC
        """).fetchall()

        return {
            "total_predictions": total,
            "average_price": round(agg["avg_price"], 2),
            "highest_price": agg["max_price"],
            "lowest_price": agg["min_price"],
            "most_searched_location": top_location_row["location"] if top_location_row else None,
            "location_counts": [dict(row) for row in location_counts],
        }
