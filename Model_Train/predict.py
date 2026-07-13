#!/usr/bin/env python3
"""
predict.py — Entry Point for In-Cabin mmWave Radar Occupancy Prediction

Usage:
    python predict.py path/to/test.csv
"""

import os
import sys
from pathlib import Path

# Auto-relaunch inside local .venv if not already running inside it
venv_dir = Path(__file__).resolve().parent / ".venv"
if venv_dir.exists() and Path(sys.prefix).resolve() != venv_dir.resolve():
    venv_python = venv_dir / "bin" / "python3"
    if not venv_python.exists():
        venv_python = venv_dir / "bin" / "python"
    if not venv_python.exists():
        venv_python = venv_dir / "Scripts" / "python.exe"
    if venv_python.exists():
        import subprocess
        sys.exit(subprocess.call([str(venv_python)] + sys.argv))

# Ensure project root is on Python path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import main

if __name__ == "__main__":
    main()
