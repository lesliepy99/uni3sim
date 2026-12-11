#!/usr/bin/env python3
"""Run and inspect the first two-die integration evaluation."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evaluation.serving.integration.evaluate_d2d import main

if __name__ == "__main__":
    raise SystemExit(main())
