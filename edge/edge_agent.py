import os
import time
import json
import base64
import threading
from kafka import KafkaProducer
from websockets.sync.client import connect as ws_connect

from edge.engine.pipeline import InferencePipeline
from edge.audio_alarm import EdgeAudioAlarm

class EdgeVideoRelayClient:
    """Luồng WebSocket client đẩy trực tiếp frame camera JPEG lên Backend server."""
    def __init__(self, ws_url: str, frame_interval_sec: float, reconnect_delay_sec: float):
        self.ws_url = ws_url
        self.frame_interval_sec = frame_interval_sec
        self.reconnect_delay_sec = reconnect_delay_sec
        self.connected = False
        self.latest_frame: bytes | None = None
        self.latest_telemetry: dict | None = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def send_frame(self, frame_bytes: bytes, telemetry: dict | None = None):
        with self.lock:
            self.latest_frame = frame_bytes
            if telemetry is not None:
                self.latest_telemetry = telemetry

    def _run_loop(self):
        while self.running:
            try:
                with ws_connect(self.ws_url, open_timeout=5) as ws:
                    self.connected = True
                    print(f"✓ [Edge Streamer] Đã kết nối WebSocket tới Backend tại {self.ws_url}")

                    while self.running and self.connected:
                        frame = None
                        tel = None
                        with self.lock:
                            frame = self.latest_frame
                            tel = self.latest_telemetry
                        if frame:
                            try:
                                ws.send(frame)
                                if tel:
                                    ws.send(json.dumps(tel))
                            except Exception:
                                self.connected = False
                                break
                        time.sleep(self.frame_interval_sec)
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
        minio_client,
        video_relay: EdgeVideoRelayClient,
        audio_alarm: EdgeAudioAlarm,
        kafka_topic_telemetry: str,
        kafka_topic_alerts: str,
        kafka_topic_commands: str,
        kafka_bootstrap_servers: str,
        minio_bucket: str,
        minio_public_url: str,
        alert_cooldown_sec: float,
        frame_interval_sec: float,
        simulate_fall_trigger_file: str,
        simulate_fall_duration_sec: float
    ):
        self.device_id = device_id
        self.pipeline = pipeline
        self.producer = kafka_producer
        self.minio_client = minio_client
        self.video_relay = video_relay
        self.audio_alarm = audio_alarm

        self.kafka_topic_telemetry = kafka_topic_telemetry
        self.kafka_topic_alerts = kafka_topic_alerts
        self.kafka_topic_commands = kafka_topic_commands
        self.kafka_bootstrap_servers = kafka_bootstrap_servers

        self.minio_bucket = minio_bucket
        self.minio_public_url = minio_public_url

        self.alert_cooldown_sec = alert_cooldown_sec
        self.frame_interval_sec = frame_interval_sec
        self.simulate_fall_trigger_file = simulate_fall_trigger_file
        self.simulate_fall_duration_sec = simulate_fall_duration_sec

        self.last_alert_time = 0.0

    def start_command_listener(self):
        """Luồng lắng nghe lệnh điều khiển từ Backend qua Kafka."""
        def _worker():
            from kafka import KafkaConsumer
            for _ in range(10):
                try:
                    consumer = KafkaConsumer(
                        self.kafka_topic_commands,
                        bootstrap_servers=self.kafka_bootstrap_servers.split(","),
                        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                        group_id=f"edge-cmd-{self.device_id}-{int(time.time())}",
                        auto_offset_reset="latest"
                    )
                    print(f"✓ [Edge Command Listener] Đang lắng nghe lệnh tại topic '{self.kafka_topic_commands}'")
                    for msg in consumer:
                        val = msg.value
                        if val.get("command") == "TRIGGER_FALL":
                            dur = float(val.get("duration_sec", 3.0))
                            self.pipeline.trigger_fall_simulation(dur)
                            print(f"⚡ [Edge Command Listener] Nhận lệnh TRIGGER_FALL {dur}s!")
                    break
                except Exception as e:
                    time.sleep(2)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def run(self):
        print("==================================================")
        print(f"  KHỞI ĐỘNG EDGE AI AGENT: {self.device_id} ")
        print("==================================================")

        self.start_command_listener()

        print("-> Bắt đầu vòng lặp suy luận AIoT tại thiết bị biên...")
        try:
            while True:
                # Kiểm tra file kích hoạt giả lập kiểm thử
                if os.path.exists(self.simulate_fall_trigger_file):
                    try:
                        os.remove(self.simulate_fall_trigger_file)
                    except Exception:
                        pass
                    self.pipeline.trigger_fall_simulation(self.simulate_fall_duration_sec)
                    print("⚡ [Edge] Kích hoạt giả lập ngã qua file trigger!")

                # Suy luận Stage 1 (YOLO-Pose) + Stage 2 (Student Anomaly INT8)
                jpeg_bytes, telemetry = self.pipeline.process_frame()
                telemetry["device_id"] = self.device_id

                # 1. Stream frame camera sang Backend qua WebSocket
                self.video_relay.send_frame(jpeg_bytes, telemetry)

                # 2. Gửi định kỳ Telemetry sang Kafka Topic
                if self.producer:
                    try:
                        self.producer.send(self.kafka_topic_telemetry, value=telemetry)
                    except Exception as e:
                        print(f"[Kafka Send Telemetry Error]: {e}")

                # 3. XỬ LÝ ANOMALY (PHÁT HIỆN TÉ NGÃ)
                if telemetry["status"] == "FALL_DETECTED":
                    now = time.time()
                    if now - self.last_alert_time > self.alert_cooldown_sec:
                        self.last_alert_time = now
                        event_id = f"evt_{self.device_id}_{int(now * 1000)}"
                        score = float(telemetry.get("anomaly_score", 0.0))

                        # Bước 3.0: PHÁT CẢNH BÁO ÂM THANH TRỰC TIẾP TRÊN THIẾT BỊ BIÊN
                        self.audio_alarm.trigger(event_id=event_id, score=score)

                        snapshot_name = f"fall_{self.device_id}_{int(now)}.jpg"

                        # Bước 3.1: Mã hoá ảnh bằng Base64 để gửi qua Kafka
                        image_base64 = base64.b64encode(jpeg_bytes).decode('utf-8')

                        # Bước 3.2: Bắn Event vào Kafka Topic
                        alert_payload = {
                            "event_id": event_id,
                            "device_id": self.device_id,
                            "timestamp": now,
                            "event_type": "FALL_DETECTED",
                            "anomaly_score": float(telemetry["anomaly_score"]),
                            "threshold": float(telemetry["threshold"]),
                            "snapshot_key": snapshot_name,
                            "model_used": telemetry.get("active_model_name", "student_int8"),
                            "image_base64": image_base64
                        }

                        if self.producer:
                            try:
                                future = self.producer.send(self.kafka_topic_alerts, value=alert_payload)
                                future.get(timeout=2)
                                print(f"🚨 [KAFKA EVENT PRODUCED]: Đã bắn cảnh báo ngã '{event_id}' vào topic '{self.kafka_topic_alerts}'")
                            except Exception as e:
                                print(f"[Kafka Send Alert Error]: {e}")

                time.sleep(self.frame_interval_sec)
        except KeyboardInterrupt:
            print("-> Đang dừng Edge Agent...")
        finally:
            self.video_relay.close()
            if self.producer:
                self.producer.flush()
                self.producer.close()

if __name__ == "__main__":
    from edge import edge_agent
    edge_agent.run()
