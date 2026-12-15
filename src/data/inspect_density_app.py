"""Punct de intrare pentru aplicatia interactiva de inspectie Streamlit.

Redirectioneaza catre modulul centralizat dezvoltat in src.ui.app.
Poate fi rulat direct cu:
    python -m streamlit run src/data/inspect_density_app.py
sau:
    python -m streamlit run src/ui/app.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit import runtime as st_runtime

if __name__ == "__main__" and not st_runtime.exists():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    app_path = PROJECT_ROOT / "src" / "ui" / "app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]],
        env=env,
        check=False,
    )
    raise SystemExit(0)

from src.ui.app import main

if __name__ == "__main__":
    main()
