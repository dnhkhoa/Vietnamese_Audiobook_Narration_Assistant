#!/usr/bin/env python
"""Launcher script for the Streamlit demo app.

Usage:
    python run_demo.py

Or directly:
    streamlit run src/demo_app/streamlit_app.py
"""
import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).parent / "src" / "demo_app" / "streamlit_app.py"


def main() -> None:
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(APP_PATH),
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
    ]
    print(f"Starting Streamlit demo: {APP_PATH}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
