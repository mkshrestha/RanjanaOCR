"""
main.py

Entry point for the PySide6 GUI.

    python app/main.py

Launches the dataset generator window over the project rooted two
directories up from this file (i.e. RanjanaOCR/).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main_window import run_app  # noqa: E402


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    sys.exit(run_app(str(project_root)))
