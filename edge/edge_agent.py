import os
import sys
import time
import json
import threading
import urllib.request
from pathlib import Path
from kafka import KafkaProducer, KafkaConsumer
from websockets.sync.client import connect as ws_connect

_EDGE_DIR = str(Path(__file__).resolve().parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from engine.pipeline import InferencePipeline
from audio_alarm import EdgeAudioAlarm


class EdgeVideoRelayClient:
    """
    Kênh WebSocket song công Event-Driven kết nối từ Edge lên Backend (/ws/edge-feed/{device_id}):
    - Luồng gửi (Sender): Đánh thức tức thì bằng threading.Event ngay khi có frame mới (độ trễ < 1ms).
    - Luồng nhận (Receiver): Tách riêng luồng đọc lệnh điều khiển (SWITCH_MODEL, TRIGGER_FALL) từ Backend.
    """

    def __init__(self, ws_url: str, frame_interval_sec: float, reconnect_delay_sec: float, on_command=None):
        self.ws_url = ws_url
        self.frame_interval_sec = frame_interval_sec
        self.reconnect_delay_sec = reconnect_delay_sec
        self.on_command = on_command
        self.connected = False
        self.latest_frame: bytes | None = None
        self.latest_telemetry: dict | None = None
        self.lock = threading.Lock()
        self._send_event = threading.Event()
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def send_frame(self, frame_bytes: bytes | None = None, telemetry: dict | None = None):
        with self.lock:
            if frame_bytes:
                self.latest_frame = frame_bytes
            if telemetry is not None:
                self.latest_telemetry = telemetry
        self._send_event.set()

    def send_telemetry(self, telemetry: dict):
        with self.lock:
            self.latest_telemetry = telemetry
        self._send_event.set()

    def clear_pending_frames(self):
        with self.lock:
            self.latest_frame = None

    def _recv_commands_worker(self, ws):
        while self.running and self.connected:
            try:
                incoming = ws.recv()
                if isinstance(incoming, str) and self.on_command:
                    self.on_command(json.loads(incoming))
            except Exception:
                self.connected = False
                self._send_event.set()
                break

    def _run_loop(self):
        while self.running:
            try:
                with ws_connect(self.ws_url, open_timeout=5) as ws:
                    self.connected = True
                    print(f"✓ [Edge Streamer] Đã kết nối WebSocket tới Backend tại {self.ws_url}")

                    recv_thread = threading.Thread(
                        target=self._recv_commands_worker, args=(ws,), daemon=True
                    )
                    recv_thread.start()

                    while self.running and self.connected:
                        self._send_event.wait(timeout=0.5)
                        self._send_event.clear()

                        with self.lock:
                            frame = self.latest_frame
                            tel = self.latest_telemetry
                            self.latest_frame = None
                            self.latest_telemetry = None

                        if frame or tel:
                            try:
                                if frame:
                                    ws.send(frame)
                                if tel:
                                    ws.send(json.dumps(tel))
                            except Exception:
                                self.connected = False
                                break
            except Exception:
                self.connected = False
                if self.on_command:
                    try:
                        self.on_command({"command": "SET_STREAMING", "enabled": False})
                    except Exception:
                        pass
                time.sleep(self.reconnect_delay_sec)

    def close(self):
        self.running = False
        self._send_event.set()


class EdgeAgent:
    def __init__(
        self,
        device_id: str,
        pipeline: InferencePipeline,
        kafka_producer: KafkaProducer | None,
        video_relay: EdgeVideoRelayClient,
        audio_alarm: EdgeAudioAlarm,
        backend_http_url: str,
        kafka_topic_telemetry: str,
        kafka_topic_alerts: str,
        kafka_topic_commands: str,
        kafka_bootstrap_servers: str,
        alert_cooldown_sec: float,
        frame_interval_sec: float,
        telemetry_kafka_interval_sec: float,
        stream_interval_sec: float = 1.0 / 60.0,
    ):
        self.device_id = device_id
        self.pipeline = pipeline
        self.producer = kafka_producer
        self.video_relay = video_relay
        self.video_relay.on_command = self.handle_command
        self.audio_alarm = audio_alarm
        self.backend_http_url = backend_http_url.rstrip("/")

        self.kafka_topic_telemetry = kafka_topic_telemetry
        self.kafka_topic_alerts = kafka_topic_alerts
        self.kafka_topic_commands = kafka_topic_commands
        self.kafka_bootstrap_servers = kafka_bootstrap_servers

        self.alert_cooldown_sec = alert_cooldown_sec
        self.frame_interval_sec = frame_interval_sec
        self.stream_interval_sec = stream_interval_sec
        self.telemetry_kafka_interval_sec = telemetry_kafka_interval_sec

        self.streaming_enabled = False
        self._running = True
        self._stream_wake_event = threading.Event()
        self.last_alert_time = 0.0
        self.last_telemetry_kafka_time = 0.0
        self.last_status = "NORMAL"
        self.last_model_key = ""

    @staticmethod
    def _build_lightweight_telemetry(telemetry: dict) -> dict:
        """
        Tạo bản tin Telemetry rút gọn (lược bỏ mảng tọa độ 17 keypoints nặng)
        khi chạy ngầm không có Frontend xem, chỉ giữ các chỉ số cho Prometheus/Grafana & Kafka Heartbeat.
        """
        slim = dict(telemetry)
        if "persons" in slim and slim["persons"]:
            slim["persons"] = [
                {k: v for k, v in p.items() if k != "keypoints"}
                for p in slim["persons"]
            ]
        return slim

    def handle_command(self, cmd_data: dict):
        """Xử lý lệnh điều khiển nhận từ Backend (qua WebSocket hoặc Kafka)."""
        cmd = cmd_data.get("command")
        if cmd == "SWITCH_MODEL":
            model_key = cmd_data.get("model") or cmd_data.get("model_key")
            if model_key:
                try:
                    self.pipeline.model_manager.load_model(model_key)
                    print(f"⚡ [Edge Command] Đã chuyển sang model: {model_key}")
                except Exception as e:
                    print(f"⚠️ [Edge Command] Lỗi chuyển model '{model_key}': {e}")
        elif cmd == "SET_STREAMING":
            enabled = bool(cmd_data.get("enabled", False))
            if enabled != self.streaming_enabled:
                self.streaming_enabled = enabled
                self._stream_wake_event.set()
                if not enabled:
                    self.pipeline.reset_stream_fps()
                    self.video_relay.clear_pending_frames()
                target_fps = round(1.0 / max(1e-6, self.stream_interval_sec))
                state_str = (
                    f"BẬT (Video {target_fps} FPS + Telemetry 10 Hz)"
                    if enabled
                    else "TẮT (Camera & AI chạy ngầm 10 Hz, Telemetry Heartbeat 5s)"
                )
                print(f"📡 [Edge Stream Control] Chế độ stream lên Backend/Frontend: {state_str}")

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

    def _start_camera_stream_worker(self):
        """
        Luồng đọc camera thích ứng 2 chế độ (Adaptive Dual-Mode):
        - Khi có Frontend xem (streaming_enabled == True): Đọc camera, mã hóa JPEG và đẩy qua WebSocket ở 60 FPS.
        - Khi chạy ngầm 24/7 (streaming_enabled == False): Hạ nhịp đọc camera xuống 10 Hz vừa khít với nhịp AI,
          tắt hoàn toàn việc nén JPEG/stream video, và thức dậy tức thì qua _stream_wake_event khi có FE kết nối.
        """
        def _stream_worker():
            while self._running:
                t0 = time.perf_counter()
                self._stream_wake_event.clear()
                raw_frame, cam_ok = self.pipeline.capture_raw_frame()
                if (
                    self.streaming_enabled
                    and cam_ok
                    and raw_frame is not None
                    and self.video_relay.connected
                ):
                    jpeg_bytes = self.pipeline.encode_jpeg(raw_frame, quality=75)
                    if jpeg_bytes:
                        self.video_relay.send_frame(frame_bytes=jpeg_bytes)

                target_interval = (
                    self.stream_interval_sec
                    if self.streaming_enabled
                    else self.frame_interval_sec
                )
                elapsed = time.perf_counter() - t0
                sleep_sec = max(0.0, target_interval - elapsed)
                if sleep_sec > 0:
                    self._stream_wake_event.wait(timeout=sleep_sec)

        threading.Thread(target=_stream_worker, daemon=True).start()

    def _upload_snapshot_claim_check(self, snapshot_key: str, snapshot_bytes: bytes) -> str:
        """
        Claim-Check Pattern: Upload trực tiếp ảnh Snapshot nhị phân lên Backend/MinIO
        thay vì nhồi chuỗi Base64 nặng vào Kafka message.
        """
        upload_url = f"{self.backend_http_url}/api/events/snapshots/{snapshot_key}"
        try:
            req = urllib.request.Request(
                upload_url,
                data=snapshot_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                if 200 <= resp.status < 300:
                    body = json.loads(resp.read().decode("utf-8"))
                    return body.get("snapshot_url") or f"/api/events/snapshots/{snapshot_key}"
        except Exception as e:
            print(f"⚠️ [Edge Snapshot Upload Warning]: Không thể upload {snapshot_key} ({e})")
        return f"/api/events/snapshots/{snapshot_key}"

    def _emit_alert_if_needed(self, jpeg_bytes: bytes, telemetry: dict):
        if telemetry.get("status") != "FALL_DETECTED":
            return

        now = time.time()
        if now - self.last_alert_time <= self.alert_cooldown_sec:
            return

        self.last_alert_time = now
        event_id = f"evt_{self.device_id}_{int(now * 1000)}"
        snapshot_key = f"fall_{self.device_id}_{int(now * 1000)}.jpg"
        score = float(telemetry.get("anomaly_score", 0.0))

        self.audio_alarm.trigger(event_id=event_id, score=score)

        # Chỉ render ảnh có vẽ khung xương đỏ khi cần lưu bằng chứng sự cố lên MinIO
        snapshot_bytes = self.pipeline.render_snapshot_jpeg(fallback_jpeg=jpeg_bytes)
        snapshot_url = self._upload_snapshot_claim_check(snapshot_key, snapshot_bytes)

        alert_payload = {
            "event_id": event_id,
            "device_id": self.device_id,
            "timestamp": now,
            "event_type": "FALL_DETECTED",
            "anomaly_score": score,
            "threshold": float(telemetry.get("threshold", 0.0)),
            "snapshot_key": snapshot_key,
            "snapshot_url": snapshot_url,
            "model_used": telemetry.get("active_model_name", "sdfa_classifier"),
        }

        if self.producer:
            try:
                future = self.producer.send(self.kafka_topic_alerts, value=alert_payload)
                future.get(timeout=2)
                print(f"🚨 [KAFKA EVENT PRODUCED]: Đã bắn cảnh báo ngã '{event_id}' (Claim-Check: {snapshot_key}) vào '{self.kafka_topic_alerts}'")
            except Exception as e:
                print(f"[Kafka Send Alert Error]: {e}")

    def run(self):
        target_stream_fps = round(1.0 / max(1e-6, self.stream_interval_sec))
        target_ai_fps = round(1.0 / max(1e-6, self.frame_interval_sec), 1)
        print("==================================================")
        print(f"  KHỞI ĐỘNG EDGE AI AGENT: {self.device_id} ")
        print("==================================================")

        self.start_command_listener()
        self._start_camera_stream_worker()
        print(
            f"-> Đã khởi chạy luồng đọc Camera ({target_stream_fps} FPS On-Demand Stream) "
            f"& vòng lặp suy luận AI 3 tầng chạy ngầm liên tục ({target_ai_fps} Hz)..."
        )

        try:
            while self._running:
                t_loop_start = time.perf_counter()

                # Lấy frame mới nhất từ luồng camera 60Hz (hoặc đọc trực tiếp nếu mới khởi động)
                raw_frame, cam_ok = self.pipeline.get_latest_raw_frame()
                if raw_frame is None and not cam_ok:
                    raw_frame, cam_ok = self.pipeline.capture_raw_frame()

                # Suy luận AI 3 tầng ở nhịp 10 FPS (không mã hóa JPEG thừa tại đây)
                _, telemetry = self.pipeline.process_frame(
                    raw_frame=raw_frame,
                    camera_connected=cam_ok,
                    encode_output_jpeg=False,
                )
                telemetry["device_id"] = self.device_id
                telemetry["streaming_enabled"] = self.streaming_enabled

                now = time.time()
                cur_status = telemetry.get("status", "NORMAL")
                cur_model = telemetry.get("active_model_key", "")
                is_heartbeat_due = (
                    cur_status != self.last_status
                    or cur_model != self.last_model_key
                    or (now - self.last_telemetry_kafka_time) >= self.telemetry_kafka_interval_sec
                )

                # Chế độ 1 (Có FE mở web): Đẩy đầy đủ Telemetry + 17 keypoints ở 10 Hz để vẽ Canvas
                if self.streaming_enabled:
                    self.video_relay.send_telemetry(telemetry)
                # Chế độ 2 (Chạy ngầm 24/7 không có FE): Chỉ gửi Heartbeat nhẹ mỗi 5s (lược bỏ keypoints) cho Prometheus/Grafana
                elif is_heartbeat_due:
                    self.video_relay.send_telemetry(self._build_lightweight_telemetry(telemetry))

                # Gửi Telemetry vào Kafka theo chu kỳ Heartbeat (5s) hoặc khi chuyển trạng thái/model
                if is_heartbeat_due:
                    self.last_telemetry_kafka_time = now
                    self.last_status = cur_status
                    self.last_model_key = cur_model
                    if self.producer:
                        try:
                            self.producer.send(
                                self.kafka_topic_telemetry,
                                value=self._build_lightweight_telemetry(telemetry),
                            )
                        except Exception as e:
                            print(f"[Kafka Send Telemetry Error]: {e}")

                # Luôn kiểm tra và bắn Alert ngã tức thì (kể cả khi không có FE stream)
                self._emit_alert_if_needed(b"", telemetry)

                # Bù trừ thời gian xử lý AI để giữ nhịp lấy mẫu 10 Hz chuẩn xác
                elapsed = time.perf_counter() - t_loop_start
                sleep_sec = max(0.0, self.frame_interval_sec - elapsed)
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
        except KeyboardInterrupt:
            print("-> Đang dừng Edge Agent...")
        finally:
            self._running = False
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


def create_edge_agent(video_source: int | str | None = None) -> EdgeAgent:
    from config import settings
    from engine import build_edge_pipeline

    pipeline = build_edge_pipeline(video_source=video_source)
    producer = setup_kafka_producer(settings.KAFKA_BOOTSTRAP_SERVERS)
    video_relay = EdgeVideoRelayClient(
        ws_url=settings.BACKEND_WS_URL,
        frame_interval_sec=settings.STREAM_INTERVAL_SEC,
        reconnect_delay_sec=settings.RECONNECT_DELAY_SEC,
    )
    return EdgeAgent(
        device_id=settings.DEVICE_ID,
        pipeline=pipeline,
        kafka_producer=producer,
        video_relay=video_relay,
        audio_alarm=EdgeAudioAlarm(),
        backend_http_url=settings.BACKEND_HTTP_URL,
        kafka_topic_telemetry=settings.KAFKA_TOPIC_TELEMETRY,
        kafka_topic_alerts=settings.KAFKA_TOPIC_ALERTS,
        kafka_topic_commands=settings.KAFKA_TOPIC_COMMANDS,
        kafka_bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
        alert_cooldown_sec=settings.ALERT_COOLDOWN_SEC,
        frame_interval_sec=settings.FRAME_INTERVAL_SEC,
        telemetry_kafka_interval_sec=settings.TELEMETRY_KAFKA_INTERVAL_SEC,
        stream_interval_sec=settings.STREAM_INTERVAL_SEC,
    )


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
