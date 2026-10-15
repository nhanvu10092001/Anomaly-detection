import os
import sys
import time
import json
import base64
import threading
from pathlib import Path
import cv2
import numpy as np
from kafka import KafkaProducer, KafkaConsumer
from websockets.sync.client import connect as ws_connect

_EDGE_DIR = str(Path(__file__).resolve().parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from engine.pipeline import InferencePipeline
from audio_alarm import EdgeAudioAlarm


class EdgeVideoRelayClient:
    """Kênh WebSocket song công kết nối từ Edge lên Backend (/ws/edge-feed/{device_id})."""

    def __init__(self, ws_url: str, frame_interval_sec: float, reconnect_delay_sec: float, on_command=None):
        self.ws_url = ws_url
        self.frame_interval_sec = frame_interval_sec
        self.reconnect_delay_sec = reconnect_delay_sec
        self.on_command = on_command
        self.connected = False
        self.latest_frame: bytes | None = None
        self.latest_telemetry: dict | None = None
        self.external_frame: bytes | None = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def send_frame(self, frame_bytes: bytes, telemetry: dict | None = None):
        with self.lock:
            self.latest_frame = frame_bytes
            if telemetry is not None:
                self.latest_telemetry = telemetry

    def pop_external_frame(self) -> bytes | None:
        with self.lock:
            frame = self.external_frame
            self.external_frame = None
            return frame

    def _run_loop(self):
        while self.running:
            try:
                with ws_connect(self.ws_url, open_timeout=5) as ws:
                    self.connected = True
                    print(f"✓ [Edge Streamer] Đã kết nối WebSocket tới Backend tại {self.ws_url}")

                    while self.running and self.connected:
                        with self.lock:
                            frame = self.latest_frame
                            tel = self.latest_telemetry
                            self.latest_frame = None

                        if frame:
                            try:
                                ws.send(frame)
                                if tel:
                                    ws.send(json.dumps(tel))
                            except Exception:
                                self.connected = False
                                break

                        # Đọc lệnh điều khiển hoặc frame webcam chuyển tiếp từ Backend (nếu có)
                        try:
                            incoming = ws.recv(timeout=0.01)
                            if isinstance(incoming, bytes):
                                with self.lock:
                                    self.external_frame = incoming
                            elif isinstance(incoming, str) and self.on_command:
                                self.on_command(json.loads(incoming))
                        except TimeoutError:
                            pass
                        except Exception:
                            self.connected = False
                            break

                        time.sleep(0.02)
            except Exception:
                self.connected = False
                time.sleep(self.reconnect_delay_sec)

    def close(self):
        self.running = False


class EdgeAgent:
    def __init__(
        self,
        device_id: str,
        pipeline: InferencePipeline,
        kafka_producer: KafkaProducer | None,
        video_relay: EdgeVideoRelayClient,
        audio_alarm: EdgeAudioAlarm,
        kafka_topic_telemetry: str,
        kafka_topic_alerts: str,
        kafka_topic_commands: str,
        kafka_bootstrap_servers: str,
        alert_cooldown_sec: float,
        frame_interval_sec: float,
        simulate_fall_trigger_file: str,
        simulate_fall_duration_sec: float,
    ):
        self.device_id = device_id
        self.pipeline = pipeline
        self.producer = kafka_producer
        self.video_relay = video_relay
        self.video_relay.on_command = self.handle_command
        self.audio_alarm = audio_alarm

        self.kafka_topic_telemetry = kafka_topic_telemetry
        self.kafka_topic_alerts = kafka_topic_alerts
        self.kafka_topic_commands = kafka_topic_commands
        self.kafka_bootstrap_servers = kafka_bootstrap_servers

        self.alert_cooldown_sec = alert_cooldown_sec
        self.frame_interval_sec = frame_interval_sec
        self.simulate_fall_trigger_file = simulate_fall_trigger_file
        self.simulate_fall_duration_sec = simulate_fall_duration_sec
        self.last_alert_time = 0.0

    def handle_command(self, cmd_data: dict):
        """Xử lý lệnh điều khiển nhận từ Backend (qua WebSocket hoặc Kafka)."""
        cmd = cmd_data.get("command")
        if cmd in ("TRIGGER_FALL", "SIMULATE_FALL"):
            dur = float(cmd_data.get("duration_sec") or cmd_data.get("duration") or 3.0)
            self.pipeline.trigger_fall_simulation(dur)
            print(f"⚡ [Edge Command] Kích hoạt mô phỏng té ngã trong {dur}s!")
        elif cmd == "SWITCH_MODEL":
            model_key = cmd_data.get("model") or cmd_data.get("model_key")
            if model_key:
                try:
                    self.pipeline.model_manager.load_model(model_key)
                    print(f"⚡ [Edge Command] Đã chuyển sang model: {model_key}")
                except Exception as e:
                    print(f"⚠️ [Edge Command] Lỗi chuyển model '{model_key}': {e}")

    def start_command_listener(self):
        """Luồng lắng nghe lệnh điều khiển từ Backend qua Kafka."""
        def _worker():
            for _ in range(10):
                try:
                    consumer = KafkaConsumer(
                        self.kafka_topic_commands,
                        bootstrap_servers=self.kafka_bootstrap_servers.split(","),
                        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                        group_id=f"edge-cmd-{self.device_id}-{int(time.time())}",
                        auto_offset_reset="latest",
                    )
                    print(f"✓ [Edge Command Listener] Đang lắng nghe lệnh tại topic '{self.kafka_topic_commands}'")
                    for msg in consumer:
                        if isinstance(msg.value, dict):
                            self.handle_command(msg.value)
                    break
                except Exception:
                    time.sleep(2)

        threading.Thread(target=_worker, daemon=True).start()

    def _emit_alert_if_needed(self, jpeg_bytes: bytes, telemetry: dict):
        if telemetry.get("status") != "FALL_DETECTED":
            return

        now = time.time()
        if now - self.last_alert_time <= self.alert_cooldown_sec:
            return

        self.last_alert_time = now
        event_id = f"evt_{self.device_id}_{int(now * 1000)}"
        score = float(telemetry.get("anomaly_score", 0.0))

        self.audio_alarm.trigger(event_id=event_id, score=score)

        alert_payload = {
            "event_id": event_id,
            "device_id": self.device_id,
            "timestamp": now,
            "event_type": "FALL_DETECTED",
            "anomaly_score": score,
            "threshold": float(telemetry.get("threshold", 0.0)),
            "snapshot_key": f"fall_{self.device_id}_{int(now)}.jpg",
            "model_used": telemetry.get("active_model_name", "supervised_classifier"),
            "image_base64": base64.b64encode(jpeg_bytes).decode("utf-8"),
        }

        if self.producer:
            try:
                future = self.producer.send(self.kafka_topic_alerts, value=alert_payload)
                future.get(timeout=2)
                print(f"🚨 [KAFKA EVENT PRODUCED]: Đã bắn cảnh báo ngã '{event_id}' vào '{self.kafka_topic_alerts}'")
            except Exception as e:
                print(f"[Kafka Send Alert Error]: {e}")

    def run(self):
        print("==================================================")
        print(f"  KHỞI ĐỘNG EDGE AI AGENT: {self.device_id} ")
        print("==================================================")

        self.start_command_listener()
        print("-> Bắt đầu vòng lặp suy luận AIoT 3 tầng tại thiết bị biên...")

        try:
            while True:
                if os.path.exists(self.simulate_fall_trigger_file):
                    try:
                        os.remove(self.simulate_fall_trigger_file)
                    except Exception:
                        pass
                    self.pipeline.trigger_fall_simulation(self.simulate_fall_duration_sec)

                ext_bytes = self.video_relay.pop_external_frame()
                if ext_bytes:
                    nparr = np.frombuffer(ext_bytes, np.uint8)
                    ext_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if ext_frame is not None:
                        jpeg_bytes, telemetry = self.pipeline.process_external_frame(ext_frame)
                    else:
                        jpeg_bytes, telemetry = self.pipeline.process_frame()
                else:
                    jpeg_bytes, telemetry = self.pipeline.process_frame()

                telemetry["device_id"] = self.device_id
                self.video_relay.send_frame(jpeg_bytes, telemetry)

                if self.producer:
                    try:
                        self.producer.send(self.kafka_topic_telemetry, value=telemetry)
                    except Exception as e:
                        print(f"[Kafka Send Telemetry Error]: {e}")

                self._emit_alert_if_needed(jpeg_bytes, telemetry)
                time.sleep(self.frame_interval_sec)
        except KeyboardInterrupt:
            print("-> Đang dừng Edge Agent...")
        finally:
            self.video_relay.close()
            if self.producer:
                self.producer.flush()
                self.producer.close()


def setup_kafka_producer(bootstrap_servers: str) -> KafkaProducer | None:
    for attempt in range(1, 10):
        try:
            producer = KafkaProducer(
                bootstrap_servers=bootstrap_servers.split(","),
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks=1,
                retries=3,
                request_timeout_ms=10000,
            )
            print(f"✓ [Edge Kafka] Đã kết nối tới Kafka Broker tại {bootstrap_servers}")
            return producer
        except Exception as e:
            print(f"-> [Edge Kafka] Đang đợi Kafka sẵn sàng (lần thử {attempt}/10): {e}")
            time.sleep(2)
    return None


def create_edge_agent() -> EdgeAgent:
    from config import settings
    from engine import build_edge_pipeline

    pipeline = build_edge_pipeline()
    producer = setup_kafka_producer(settings.KAFKA_BOOTSTRAP_SERVERS)
    video_relay = EdgeVideoRelayClient(
        ws_url=settings.BACKEND_WS_URL,
        frame_interval_sec=settings.FRAME_INTERVAL_SEC,
        reconnect_delay_sec=settings.RECONNECT_DELAY_SEC,
    )
    return EdgeAgent(
        device_id=settings.DEVICE_ID,
        pipeline=pipeline,
        kafka_producer=producer,
        video_relay=video_relay,
        audio_alarm=EdgeAudioAlarm(),
        kafka_topic_telemetry=settings.KAFKA_TOPIC_TELEMETRY,
        kafka_topic_alerts=settings.KAFKA_TOPIC_ALERTS,
        kafka_topic_commands=settings.KAFKA_TOPIC_COMMANDS,
        kafka_bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
        alert_cooldown_sec=settings.ALERT_COOLDOWN_SEC,
        frame_interval_sec=settings.FRAME_INTERVAL_SEC,
        simulate_fall_trigger_file=settings.SIMULATE_FALL_TRIGGER_FILE,
        simulate_fall_duration_sec=settings.SIMULATE_FALL_DURATION_SEC,
    )


if __name__ == "__main__":
    create_edge_agent().run()
