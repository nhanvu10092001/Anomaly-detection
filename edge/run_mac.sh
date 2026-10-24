#!/bin/bash
cd "$(dirname "$0")"
source .venv/bin/activate
export BACKEND_WS_URL="ws://localhost:8000/ws/edge-feed/{device_id}"
export KAFKA_BOOTSTRAP_SERVERS=localhost:9092
python edge_agent.py --source 0
