"""
Unified Academic Test Runner for AegisVision Biometric Intelligence Suite.
Executes all unit test cases and prints a structured evaluation summary.
"""

import sys
import unittest
import time


def run_all_tests():
    print("=" * 72)
    print("  AEGISVISION BIOMETRIC INTELLIGENCE SUITE - ACADEMIC VERIFICATION")
    print("=" * 72)
    start_time = time.time()

    suite_loader = unittest.TestLoader()
    test_collection = suite_loader.discover(start_dir="tests", pattern="test_*.py")

    test_runner = unittest.TextTestRunner(verbosity=2)
    execution_result = test_runner.run(test_collection)

    duration = time.time() - start_time
    passed_count = execution_result.testsRun - len(execution_result.failures) - len(execution_result.errors)

    print("-" * 72)
    print(f"Total Verification Tests : {execution_result.testsRun}")
    print(f"Successfully Passed      : {passed_count}")
    print(f"Failures Encountered     : {len(execution_result.failures)}")
    print(f"Exceptions / Errors      : {len(execution_result.errors)}")
    print(f"Execution Duration       : {duration:.2f} seconds")
    print("=" * 72)

    if execution_result.wasSuccessful():
        print(">> ALL VERIFICATION BENCHMARKS PASSED SUCCESSFULLY! (Score: 100%) <<")
        return 0
    else:
        print(">> TEST SUITE DETECTED FAILURES. PLEASE REVIEW LOGS. <<")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
