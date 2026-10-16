'use client';

import { useState, useEffect, useCallback } from 'react';

export interface TrackedPersonTelemetry {
  track_id: number;
  status: 'NORMAL' | 'FALL_DETECTED';
  anomaly_score: number;
  buffer_len: number;
  bbox: [number, number, number, number];
  keypoints?: [number, number][];
}

export interface TelemetryData {
  timestamp: number;
  device_id?: string;
  camera_connected?: boolean;
  streaming_enabled?: boolean;
  status: 'NORMAL' | 'FALL_DETECTED';
  anomaly_score: number;
  threshold: number;
  fps: number;
  stream_fps?: number;
  latency_total_ms: number;
  latency_stage0_ms?: number;
  latency_stage1_ms: number;
  latency_stage2_ms: number;
  stage0_person_present?: boolean;
  stage0_prob?: number;
  person_count?: number;
  persons?: TrackedPersonTelemetry[];
  active_model_key: string;
  active_model_name: string;
  model_size: string;
  available_models?: Record<string, { name: string; size_str: string; threshold: number }>;
}

export interface FallAlert {
  event_id: string;
  device_id: string;
  timestamp: number;
  event_type: string;
  anomaly_score: number;
  threshold: number;
  snapshot_url: string;
  snapshot_key?: string;
  model_used?: string;
  acknowledged?: boolean;
}

export type CameraState = 'starting' | 'live' | 'error';

const HISTORY_LENGTH = 50;

function resolveInitialBackendUrl(fallback: string): string {
  if (typeof window !== 'undefined' && window.location.hostname) {
    return `http://${window.location.hostname}:8000`;
  }
  return fallback;
}

export interface ModelInfo {
  name: string;
  size_str: string;
  threshold: number;
}

const DEFAULT_MODELS: Record<string, ModelInfo> = {
  supervised_classifier: {
    name: 'Supervised 1D-CNN Classifier INT8 (ONNX Runtime)',
    size_str: '94.7 KB',
    threshold: 0.5,
  },
  pruned_student: {
    name: 'Pruned Student 1D-CNN AutoEncoder INT8 (ONNX Runtime)',
    size_str: '43.0 KB',
    threshold: 0.066803,
  },
};

export function useWebSocketStream(initialBackendUrl: string = 'http://localhost:8000') {
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [streamFps, setStreamFps] = useState<number>(0);
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [scoreHistory, setScoreHistory] = useState<number[]>([]);
  const [isConnected, setIsConnected] = useState<boolean>(false);
  const [cameraState, setCameraState] = useState<CameraState>('starting');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [alerts, setAlerts] = useState<FallAlert[]>([]);
  const [latestAlert, setLatestAlert] = useState<FallAlert | null>(null);
  const [availableModels, setAvailableModels] = useState<Record<string, ModelInfo>>(DEFAULT_MODELS);
  const [isSwitchingModel, setIsSwitchingModel] = useState<boolean>(false);
  const [backendUrl] = useState<string>(() => resolveInitialBackendUrl(initialBackendUrl));
  const [reconnectToken, setReconnectToken] = useState<number>(0);

  const wsBase = backendUrl.replace(/^http/, 'ws');

  // Nạp lịch sử sự cố ban đầu và danh sách model từ Backend
  useEffect(() => {
    let active = true;
    fetch(`${backendUrl}/api/events?limit=30`)
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (active && json?.events) setAlerts(json.events);
      })
      .catch((err) => {
        console.warn('Không thể nạp lịch sử sự kiện:', err);
      });

    fetch(`${backendUrl}/api/models`)
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (active && json?.models) {
          setAvailableModels(json.models);
        }
      })
      .catch(() => {
        // Fallback giữ nguyên DEFAULT_MODELS
      });

    return () => {
      active = false;
    };
  }, [backendUrl, reconnectToken]);

  // Luồng 1: Nhận Raw Frame JPEG (60 FPS On-Demand) trực tiếp từ thiết bị Edge qua /ws/video
  useEffect(() => {
    let active = true;
    let wsVideo: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let lastUrl: string | null = null;
    const frameTimes: number[] = [];
    let lastFpsUpdate = 0;

    function connectVideo() {
      if (!active) return;
      setCameraState((prev) => (prev === 'live' ? 'live' : 'starting'));
      wsVideo = new WebSocket(`${wsBase}/ws/video`);
      wsVideo.binaryType = 'blob';

      wsVideo.onopen = () => {
        if (!active) return;
        setIsConnected(true);
        setCameraError(null);
      };

      wsVideo.onmessage = (event) => {
        if (!active) return;
        if (event.data instanceof Blob && event.data.size > 0) {
          const now = performance.now();
          frameTimes.push(now);
          while (frameTimes.length > 60) {
            frameTimes.shift();
          }
          if (frameTimes.length > 1 && now - lastFpsUpdate >= 250) {
            const spanSec = (frameTimes[frameTimes.length - 1] - frameTimes[0]) / 1000;
            if (spanSec > 0) {
              setStreamFps((frameTimes.length - 1) / spanSec);
            }
            lastFpsUpdate = now;
          }

          const url = URL.createObjectURL(event.data);
          const old = lastUrl;
          lastUrl = url;
          setFrameUrl(url);
          setCameraState('live');
          setCameraError(null);
          if (old) setTimeout(() => URL.revokeObjectURL(old), 150);
        }
      };

      wsVideo.onclose = () => {
        if (!active) return;
        setIsConnected(false);
        setStreamFps(0);
        retryTimer = setTimeout(connectVideo, 2000);
      };

      wsVideo.onerror = () => {
        if (active) {
          setCameraError('Đang chờ kết nối luồng video từ thiết bị biên...');
        }
        wsVideo?.close();
      };
    }

    connectVideo();

    return () => {
      active = false;
      if (retryTimer) clearTimeout(retryTimer);
      if (wsVideo) {
        wsVideo.onclose = null;
        wsVideo.close();
      }
      if (lastUrl) URL.revokeObjectURL(lastUrl);
    };
  }, [wsBase, reconnectToken]);

  // Luồng 2: Nhận Telemetry (kèm tọa độ 17 keypoints) và Cảnh báo ngã qua /ws/telemetry
  useEffect(() => {
    let active = true;
    let wsTel: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    function connectTelemetry() {
      if (!active) return;
      wsTel = new WebSocket(`${wsBase}/ws/telemetry`);

      wsTel.onopen = () => {
        if (active) setIsConnected(true);
      };

      wsTel.onmessage = (event) => {
        if (!active || typeof event.data !== 'string') return;
        try {
          const parsed = JSON.parse(event.data);
          if (parsed.type === 'NEW_FALL_ALERT' && parsed.data) {
            const item: FallAlert = parsed.data;
            setLatestAlert(item);
            setAlerts((prev) => [item, ...prev.filter((a) => a.event_id !== item.event_id)]);
            return;
          }

          const data: TelemetryData = parsed;
          setTelemetry(data);
          if (data.camera_connected === false) {
            setCameraState('error');
            setCameraError('Thiết bị biên chưa nhận được tín hiệu từ camera vật lý (/dev/video0)');
          }
          if (data.available_models) {
            setAvailableModels(data.available_models);
          }
          if (typeof data.anomaly_score === 'number') {
            setScoreHistory((prev) => [...prev, data.anomaly_score].slice(-HISTORY_LENGTH));
          }
        } catch (err) {
          console.error('Lỗi parse telemetry/alert:', err);
        }
      };

      wsTel.onclose = () => {
        if (active) retryTimer = setTimeout(connectTelemetry, 2000);
      };

      wsTel.onerror = () => wsTel?.close();
    }

    connectTelemetry();

    return () => {
      active = false;
      if (retryTimer) clearTimeout(retryTimer);
      if (wsTel) {
        wsTel.onclose = null;
        wsTel.close();
      }
    };
  }, [wsBase, reconnectToken]);

  const retryCamera = useCallback(() => setReconnectToken((n) => n + 1), []);

  const switchModel = useCallback(async (modelKey: string) => {
    setIsSwitchingModel(true);
    try {
      await fetch(`${backendUrl}/api/models/switch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_key: modelKey })
      });
    } catch (err) {
      console.error('Lỗi chuyển đổi mô hình:', err);
    } finally {
      setTimeout(() => setIsSwitchingModel(false), 600);
    }
  }, [backendUrl]);

  const acknowledgeAlert = useCallback(async (eventId: string) => {
    try {
      const res = await fetch(`${backendUrl}/api/events/${eventId}/acknowledge`, { method: 'POST' });
      if (res.ok) {
        setAlerts((prev) => prev.map((a) => (a.event_id === eventId ? { ...a, acknowledged: true } : a)));
        setLatestAlert((cur) => (cur?.event_id === eventId ? null : cur));
      }
    } catch (err) {
      console.error('Lỗi xác nhận alert:', err);
    }
  }, [backendUrl]);

  return {
    frameUrl,
    streamFps,
    telemetry,
    scoreHistory,
    isConnected,
    cameraState,
    cameraError,
    alerts,
    latestAlert,
    availableModels,
    isSwitchingModel,
    backendUrl,
    retryCamera,
    switchModel,
    acknowledgeAlert
  };
}
