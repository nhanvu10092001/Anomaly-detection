from prometheus_client import Gauge, Counter

aiot_anomaly_score = Gauge("aiot_anomaly_score", "Current Anomaly Score from Edge", ["device_id"])
aiot_fps = Gauge("aiot_fps", "Current FPS from Edge", ["device_id"])
aiot_latency_total_ms = Gauge("aiot_latency_total_ms", "Total Latency MS", ["device_id"])
aiot_fall_events_total = Counter("aiot_fall_events_total", "Total Fall Events Detected", ["device_id"])

def update_metrics(telemetry: dict):
    device_id = telemetry.get("device_id", "unknown")
    if "anomaly_score" in telemetry:
        aiot_anomaly_score.labels(device_id=device_id).set(telemetry["anomaly_score"])
    if "fps" in telemetry:
        aiot_fps.labels(device_id=device_id).set(telemetry["fps"])
    if "latency_total_ms" in telemetry:
        aiot_latency_total_ms.labels(device_id=device_id).set(telemetry["latency_total_ms"])

def increment_fall_event(device_id: str):
    aiot_fall_events_total.labels(device_id=device_id).inc()
