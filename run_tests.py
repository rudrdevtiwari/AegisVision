"""
Unified Verification Suite for SpatialVision: 3D Robot Perception & Tracking Engine.
Discovers and executes all mathematical, kinematic projection, and tracking test cases.
"""

import sys
import os
import unittest
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def run_all_tests():
    print("=" * 76)
    print("  SPATIALVISION: 3D ROBOT PERCEPTION & SPATIAL TRACKING - VERIFICATION SUITE")
    print("=" * 76)
    start_time = time.time()

    suite_loader = unittest.TestLoader()
    test_collection = suite_loader.discover(start_dir="tests", pattern="test_*.py")

    test_runner = unittest.TextTestRunner(verbosity=2)
    execution_result = test_runner.run(test_collection)

    duration = time.time() - start_time
    passed_count = execution_result.testsRun - len(execution_result.failures) - len(execution_result.errors)

    print("-" * 76)
    print(f"Total Verification Tests : {execution_result.testsRun}")
    print(f"Successfully Passed      : {passed_count}")
    print(f"Failures Encountered     : {len(execution_result.failures)}")
    print(f"Exceptions / Errors      : {len(execution_result.errors)}")
    print(f"Execution Duration       : {duration:.2f} seconds")
    print("=" * 76)

    if execution_result.wasSuccessful():
        print(">> ALL ROBOTICS PERCEPTION BENCHMARKS PASSED SUCCESSFULLY! (Score: 100%) <<")
        return 0
    else:
        print(">> TEST SUITE DETECTED FAILURES. PLEASE REVIEW LOGS. <<")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
