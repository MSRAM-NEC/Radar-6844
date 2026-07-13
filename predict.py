#!/usr/bin/env python3
"""
predict.py — Convenience Wrapper for In-Cabin mmWave Radar Occupancy Prediction

Runs the prediction pipeline located in Model_Train/predict.py.
"""

import os
import sys
from pathlib import Path

MODEL_TRAIN_DIR = Path(__file__).resolve().parent / "Model_Train"

if __name__ == "__main__":
    target_script = MODEL_TRAIN_DIR / "predict.py"
    venv_python = MODEL_TRAIN_DIR / ".venv" / "bin" / "python3"

    python_exe = str(venv_python) if venv_python.exists() else sys.executable
    os.execv(python_exe, [python_exe, str(target_script)] + sys.argv[1:])
