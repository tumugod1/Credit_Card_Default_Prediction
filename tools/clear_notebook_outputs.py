"""Clears outputs and execution counts from notebooks in the repository.

Usage: python tools/clear_notebook_outputs.py
"""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
nb_paths = list((root / "notebooks").glob("*.ipynb"))
for nb in nb_paths:
    changed = False
    with nb.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "cells" in data:
        for cell in data["cells"]:
            if cell.get("outputs"):
                cell["outputs"] = []
                changed = True
            if cell.get("execution_count") is not None:
                cell["execution_count"] = None
                changed = True
    if changed:
        with nb.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, ensure_ascii=False)
        print(f"Cleared outputs: {nb}")
    else:
        print(f"No outputs to clear: {nb}")
