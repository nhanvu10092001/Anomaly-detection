
import argparse, json, math, time, urllib.request
from pathlib import Path

import cv2
import numpy as np
from websockets.sync.client import connect

W, H = 640, 480
MODELS = {
    "sdfa_classifier": {"name": "SDFA SGCN + Sep-TCN Fall Classifier INT8", "size_str": "113.8 KB", "threshold": 0.645},
    "supervised_classifier": {"name": "Supervised 1D-CNN Classifier INT8", "size_str": "94.7 KB", "threshold": 0.45},
}


def skeleton(cx, cy, fallen):
    """17 keypoint COCO đơn giản: đứng thẳng hoặc nằm ngang."""
    pts = []
    for i in range(17):
        if fallen:
            pts.append([cx - 90 + i * 11, cy + 60 + (i % 3) * 6])
        else:
            pts.append([cx + (i % 5 - 2) * 14, cy - 110 + i * 14])
    return pts


def make_frame(t, fallen, label):
    img = np.full((H, W, 3), 28, np.uint8)
    cv2.putText(img, f"SIMULATED EDGE  {label}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cx = int(W / 2 + 120 * math.sin(t / 3))
    cv2.circle(img, (cx, 250), 6, (80, 200, 80) if not fallen else (60, 60, 230), -1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes(), cx


def load_model_stats():
    """Dùng số đo thật nếu đã chạy ml_pipeline/measure_model_stats.py; không có thì để trống (dashboard hiện '—')."""
    try:
        return json.loads((Path(__file__).resolve().parent.parent / "edge" / "assets" / "model_stats.json").read_text())
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="localhost:8000")
    ap.add_argument("--kafka", default=None, help="vd localhost:9092; bỏ trống = không bắn alert")
    ap.add_argument("--device", default="edge-sim-01")
    ap.add_argument("--fall-after", type=float, default=15.0, help="giây trước khi mô phỏng té ngã (0 = không ngã)")
    ap.add_argument("--fall-every", type=float, default=0.0, help="lặp lại kịch bản ngã mỗi N giây (0 = chỉ một lần)")
    ap.add_argument("--duration", type=float, default=0.0, help="tổng thời gian chạy (0 = vô hạn)")
    a = ap.parse_args()

    producer = None
    if a.kafka:
        from kafka import KafkaProducer
        producer = KafkaProducer(bootstrap_servers=a.kafka.split(","), value_serializer=lambda v: json.dumps(v).encode())

    model_stats = load_model_stats()
    state = {"model": "supervised_classifier"}
    t0, last_alert, fall_done = time.time(), 0.0, False
    with connect(f"ws://{a.backend}/ws/edge-feed/{a.device}", open_timeout=5) as ws:
        print(f"✓ Đã kết nối backend ws://{a.backend}/ws/edge-feed/{a.device}")
        while True:
            t = time.time() - t0
            if a.duration and t > a.duration:
                break
            cycle = t % a.fall_every if a.fall_every else t
            fallen = a.fall_after > 0 and cycle >= a.fall_after and (a.fall_every or not fall_done) and cycle < a.fall_after + 5
            m = MODELS[state["model"]]
            frame, cx = make_frame(t, fallen, "FALL" if fallen else "OK")
            score = (0.8 + 0.1 * math.sin(t * 5)) if fallen else 0.05 + 0.03 * abs(math.sin(t))
            tel = {
                "timestamp": time.time(), "device_id": a.device, "camera_connected": True,
                "status": "FALL_DETECTED" if fallen else "NORMAL", "anomaly_score": round(score, 4), "threshold": m["threshold"],
                "fps": round(9.7 + 0.3 * math.sin(t), 1), "latency_total_ms": round(15.8 + 2 * math.sin(t * 2), 2), "latency_stage0_ms": 0.46,
                "latency_stage1_ms": round(15.26 + 2 * math.sin(t * 2), 2), "latency_stage2_ms": 0.08,
                "ram_mb": round(612 + 8 * math.sin(t / 5) + t * 0.05, 1), "ram_percent": 38.5, "model_stats": model_stats,
                "stage0_person_present": True, "stage0_prob": 0.97, "person_count": 1,
                "persons": [{"track_id": 1, "status": "FALL_DETECTED" if fallen else "NORMAL", "anomaly_score": round(score, 4),
                             "buffer_len": 30, "raw_score": round(score / (0.95 if fallen else 0.3), 4), "posture_factor": 0.95 if fallen else 0.3,
                             "over_count": 5 if fallen else 0, "debounce_min": 3, "debounce_window": 5, "bbox": [cx - 70, 130, cx + 70, 380], "keypoints": skeleton(cx, 250, fallen)}],
                "active_model_key": state["model"], "active_model_name": m["name"], "model_size": m["size_str"], "available_models": MODELS,
            }
            ws.send(frame)
            ws.send(json.dumps(tel))

            if fallen and time.time() - last_alert > 8:
                last_alert, fall_done = time.time(), True
                key = f"fall_{a.device}_{int(last_alert * 1000)}.jpg"
                req = urllib.request.Request(f"http://{a.backend}/api/events/snapshots/{key}", data=frame, method="POST", headers={"Content-Type": "image/jpeg"})
                try:
                    urllib.request.urlopen(req, timeout=3)
                except Exception as e:
                    print("⚠ upload snapshot lỗi:", e)
                alert = {"event_id": f"evt_{a.device}_{int(last_alert * 1000)}", "device_id": a.device, "timestamp": last_alert,
                         "event_type": "FALL_DETECTED", "anomaly_score": tel["anomaly_score"], "threshold": m["threshold"],
                         "snapshot_key": key, "snapshot_url": f"/api/events/snapshots/{key}", "model_used": state["model"]}
                if producer:
                    producer.send("aiot.alerts", alert).get(timeout=3)
                    print("🚨 Đã bắn alert vào Kafka:", alert["event_id"])
                else:
                    print("ℹ Không có --kafka: bỏ qua alert (chỉ kiểm tra luồng video/telemetry)")

            try:  # nhận lệnh SWITCH_MODEL từ dashboard
                msg = ws.recv(timeout=0.0001)
                cmd = json.loads(msg) if isinstance(msg, str) else {}
                if cmd.get("command") == "SWITCH_MODEL" and (cmd.get("model") in MODELS):
                    state["model"] = cmd["model"]
                    print("⚡ Chuyển model:", state["model"])
            except TimeoutError:
                pass
            time.sleep(0.1)


if __name__ == "__main__":
    main()
