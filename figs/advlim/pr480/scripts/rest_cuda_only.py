#!/usr/bin/env python3
"""Run one case of tests/test_acoustic_filter_rest.py on CUDA only (the script itself runs CPU first and stops at the
CPU assertion on main, so the CUDA part needs its own process there). Prints the test's own lines, then PASS/FAIL cuda <case>."""
import sys, os, traceback
tree, case = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(tree, "tests"))
import test_acoustic_filter_rest as T
try:
    T.CASES[case]("cuda"); print(f"PASS cuda {case}", flush=True)
except AssertionError as e:
    print(f"FAIL cuda {case}: AssertionError {e}", flush=True); sys.exit(1)
