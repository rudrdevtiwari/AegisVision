"""
Unit Verification Test Suite for AegisVision SQLite Persistence Architecture.
Validates student profile CRUD operations, temporal cooldown deduplication,
log filtering, and aggregate analytics calculations.
"""

import unittest
import tempfile
import os
from pathlib import Path
from src.database import DatabaseManager


class TestDatabaseManager(unittest.TestCase):
    """Test suite executing rigorous checks on DatabaseManager operations."""

    def setUp(self):
        # Create an isolated temporary database for test execution
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.temp_file.close()
        self.db_instance = DatabaseManager(db_path=Path(self.temp_file.name))

    def tearDown(self):
        # Purge temporary test database
        if os.path.exists(self.temp_file.name):
            os.remove(self.temp_file.name)

    def test_user_registration_and_retrieval(self):
        """Verify student candidate insertion and attribute query retrieval."""
        registered = self.db_instance.add_user(
            user_id="STU_101",
            name="Rudr Dev Tiwari",
            roll_no="24BAI10282",
            department="CSE-AIML",
            sample_count=10,
        )
        self.assertTrue(registered)

        fetched = self.db_instance.get_user_by_id("STU_101")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["name"], "Rudr Dev Tiwari")
        self.assertEqual(fetched["roll_no"], "24BAI10282")
        self.assertEqual(fetched["department"], "CSE-AIML")

    def test_attendance_logging_and_cooldown(self):
        """Validate attendance logging and cooldown deduplication rejection."""
        self.db_instance.add_user("STU_102", "Aarav Sharma", "24BAI10283", "CSE")

        # Initial check-in event must succeed
        ok, msg = self.db_instance.log_attendance("STU_102", "Aarav Sharma", 94.5, cooldown_seconds=5)
        self.assertTrue(ok)
        self.assertIn("Attendance marked", msg)

        # Immediate secondary check-in within cooldown must be suppressed
        ok2, msg2 = self.db_instance.log_attendance("STU_102", "Aarav Sharma", 95.0, cooldown_seconds=5)
        self.assertFalse(ok2)
        self.assertIn("recently verified", msg2)

    def test_attendance_query_and_filtering(self):
        """Validate log queries with candidate user_id filtering."""
        self.db_instance.add_user("STU_103", "Kavya Menon", "24BAI10284", "IT")
        self.db_instance.log_attendance("STU_103", "Kavya Menon", 91.5)

        logs = self.db_instance.get_attendance_logs(user_id="STU_103")
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["user_name"], "Kavya Menon")
        self.assertEqual(logs[0]["status"], "Present")

    def test_analytics_statistics(self):
        """Verify aggregate metrics, attendance count, and absence calculations."""
        self.db_instance.add_user("STU_110", "Candidate A", "24BAI10285")
        self.db_instance.add_user("STU_120", "Candidate B", "24BAI10286")
        self.db_instance.log_attendance("STU_110", "Candidate A", 96.0)

        stats = self.db_instance.get_attendance_stats()
        self.assertEqual(stats["total_users"], 2)
        self.assertEqual(stats["present_today"], 1)
        self.assertEqual(stats["absent_today"], 1)

    def test_delete_user_soft_delete(self):
        """Validate soft-delete operation removes student from active queries."""
        self.db_instance.add_user("STU_199", "Candidate Test", "24BAI10299")
        deleted = self.db_instance.delete_user("STU_199")
        self.assertTrue(deleted)
        active_candidates = self.db_instance.get_all_users()
        self.assertNotIn("STU_199", [c["user_id"] for c in active_candidates])


if __name__ == "__main__":
    unittest.main()
