"""
Transactional Persistence Layer for AegisVision Biometric Attendance Architecture.
Implements thread-safe SQLite routines for Student Registry, Temporal Attendance Logging,
Cooldown Buddy-Marking Mitigation, and Analytics Aggregation.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from src.config import DB_PATH


class DatabaseManager:
    """Encapsulates SQLite relational operations and transactional integrity for AegisVision."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = str(db_path)
        self.init_db()

    @contextmanager
    def _get_connection(self):
        """Yield an isolated SQLite transaction context, closing connection upon exit."""
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def init_db(self) -> None:
        """Establish relational schemas for enrolled identities and biometric audit ledgers."""
        with self._get_connection() as conn:
            db_cursor = conn.cursor()

            # Enrolled Student Registry Table
            db_cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    roll_no TEXT UNIQUE,
                    department TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    sample_count INTEGER DEFAULT 0,
                    is_active INTEGER DEFAULT 1
                )
            """)

            # Attendance Verification Ledger Table
            db_cursor.execute("""
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    user_name TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    date TEXT NOT NULL,
                    time TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT DEFAULT 'Present',
                    FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
            """)
            conn.commit()

    # -------------------------------------------------------------
    # Student Profile Management
    # -------------------------------------------------------------
    def add_user(
        self,
        user_id: str,
        name: str,
        roll_no: str = "",
        department: str = "Computer Science & Engineering",
        sample_count: int = 0,
    ) -> bool:
        """Persist or update an enrolled student profile in the database."""
        clean_roll = roll_no.strip() if (roll_no and roll_no.strip()) else None
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                    INSERT INTO users (user_id, name, roll_no, department, sample_count, is_active)
                    VALUES (?, ?, ?, ?, ?, 1)
                    ON CONFLICT(user_id) DO UPDATE SET
                        name = excluded.name,
                        roll_no = excluded.roll_no,
                        department = excluded.department,
                        sample_count = excluded.sample_count,
                        is_active = 1
                """, (user_id.strip(), name.strip(), clean_roll, department.strip(), sample_count))
                conn.commit()
                return True
            except sqlite3.Error as sql_err:
                print(f"[AEGIS DB ERROR] Student profile insertion failure: {sql_err}")
                return False

    def get_all_users(self) -> List[Dict]:
        """Retrieve all active student profiles indexed alphabetically."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE is_active = 1 ORDER BY name ASC")
            return [dict(record) for record in cursor.fetchall()]

    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        """Fetch student profile matching the given unique identifier."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id.strip(),))
            row_match = cursor.fetchone()
            return dict(row_match) if row_match else None

    def update_user_sample_count(self, user_id: str, count: int) -> bool:
        """Update the quantity of enrolled biometric face crops for a candidate."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET sample_count = ? WHERE user_id = ?", (count, user_id.strip()))
            conn.commit()
            return cursor.rowcount > 0

    def delete_user(self, user_id: str) -> bool:
        """Mark a student profile as deactivated via soft-delete."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET is_active = 0 WHERE user_id = ?", (user_id.strip(),))
            conn.commit()
            return cursor.rowcount > 0

    def clear_all_data(self) -> bool:
        """Purge all user registrations and attendance logs from database."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM attendance_logs")
            cursor.execute("DELETE FROM users")
            try:
                cursor.execute("DELETE FROM sqlite_sequence WHERE name IN ('attendance_logs', 'users')")
            except sqlite3.Error:
                pass
            conn.commit()
            return True

    # -------------------------------------------------------------
    # Biometric Attendance Verification & Cooldown Guard
    # -------------------------------------------------------------
    def log_attendance(
        self,
        user_id: str,
        name: str,
        confidence: float,
        cooldown_seconds: int = 10,
    ) -> Tuple[bool, str]:
        """
        Record a verified attendance event enforcing temporal deduplication cooldown.
        Prevents redundant entries and buddy-marking.
        Returns: (success: bool, notification_message: str)
        """
        current_dt = datetime.now()
        iso_date = current_dt.strftime("%Y-%m-%d")
        clock_time = current_dt.strftime("%H:%M:%S")

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Enforce temporal cooldown deduplication constraint
            cursor.execute("""
                SELECT timestamp FROM attendance_logs
                WHERE user_id = ? AND date = ?
                ORDER BY id DESC LIMIT 1
            """, (user_id, iso_date))
            prior_entry = cursor.fetchone()

            if prior_entry:
                prior_time = datetime.strptime(prior_entry["timestamp"], "%Y-%m-%d %H:%M:%S")
                elapsed_delta = (current_dt - prior_time).total_seconds()
                if elapsed_delta < cooldown_seconds:
                    return False, f"Attendance recently verified for {name} ({int(elapsed_delta)}s ago; cooldown active)."

            cursor.execute("""
                INSERT INTO attendance_logs (user_id, user_name, timestamp, date, time, confidence, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id,
                name,
                current_dt.strftime("%Y-%m-%d %H:%M:%S"),
                iso_date,
                clock_time,
                round(confidence, 2),
                "Present",
            ))
            conn.commit()
            return True, f"Attendance marked for {name} ({user_id}) at {clock_time}"

    def get_attendance_logs(
        self,
        date: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict]:
        """Query historical attendance logs with optional date or identity filtering."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            sql_clause = "SELECT * FROM attendance_logs WHERE 1=1"
            query_params = []

            if date:
                sql_clause += " AND date = ?"
                query_params.append(date)
            if user_id:
                sql_clause += " AND user_id = ?"
                query_params.append(user_id)

            sql_clause += " ORDER BY id DESC LIMIT ?"
            query_params.append(limit)

            cursor.execute(sql_clause, tuple(query_params))
            return [dict(record) for record in cursor.fetchall()]

    def get_attendance_stats(self) -> Dict:
        """Compute aggregate performance and attendance statistics for reporting."""
        current_date = datetime.now().strftime("%Y-%m-%d")
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) as total_registered FROM users WHERE is_active = 1")
            total_registered = cursor.fetchone()["total_registered"]

            cursor.execute("SELECT COUNT(DISTINCT user_id) as present_count FROM attendance_logs WHERE date = ?", (current_date,))
            present_today = cursor.fetchone()["present_count"]

            cursor.execute("SELECT COUNT(*) as total_entries FROM attendance_logs")
            total_logs = cursor.fetchone()["total_entries"]

            cursor.execute("""
                SELECT date, COUNT(DISTINCT user_id) as count
                FROM attendance_logs
                GROUP BY date
                ORDER BY date DESC LIMIT 7
            """)
            weekly_distribution = [dict(record) for record in cursor.fetchall()]

            return {
                "total_users": total_registered,
                "present_today": present_today,
                "absent_today": max(0, total_registered - present_today),
                "total_logs": total_logs,
                "weekly_trend": weekly_distribution,
            }
