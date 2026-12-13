"""Embed the medical knowledge base ahead of time (otherwise done on the first chat).

    python scripts/build_index.py [--force]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main  # noqa: E402

if __name__ == "__main__":
    engine = main.get_engine()
    if "--force" in sys.argv:
        engine.kb.build(force=True)
    print(f"Index ready: {len(engine.kb.entries)} entries -> {main.settings.index_path}")
