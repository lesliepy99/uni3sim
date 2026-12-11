#!/usr/bin/env python3
"""Run and inspect hypothetical chiplet parameter sweeps."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from evaluation.serving.integration.evaluate_chiplet import main
if __name__=='__main__':raise SystemExit(main())
