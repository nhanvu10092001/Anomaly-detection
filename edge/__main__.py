import sys
from pathlib import Path

_EDGE_DIR = str(Path(__file__).resolve().parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from edge_agent import create_edge_agent

if __name__ == "__main__":
    create_edge_agent().run()
