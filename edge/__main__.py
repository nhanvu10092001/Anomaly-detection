import sys
from pathlib import Path

_EDGE_DIR = str(Path(__file__).resolve().parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from edge_agent import create_edge_agent

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Edge AIoT Fall Detection Agent - 3-Stage Cascaded ONNX Pipeline"
    )
    parser.add_argument(
        "--source",
        dest="video_source",
        default=None,
        help="Nguồn video đầu vào: 0 (webcam mặc định), 1, /dev/video0, RTSP stream hoặc đường dẫn file MP4",
    )
    args = parser.parse_args()

    source = args.video_source
    if source is not None and str(source).isdigit():
        source = int(source)

    create_edge_agent(video_source=source).run()
