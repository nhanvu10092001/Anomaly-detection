import sys
from pathlib import Path

_EDGE_DIR = str(Path(__file__).resolve().parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from config import settings
from edge_agent import EdgeAgent, EdgeVideoRelayClient, create_edge_agent
from audio_alarm import EdgeAudioAlarm

__all__ = [
    "settings",
    "EdgeAgent",
    "EdgeVideoRelayClient",
    "create_edge_agent",
    "EdgeAudioAlarm",
]
