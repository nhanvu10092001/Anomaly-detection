'use client';

import { useState, useEffect, useCallback } from 'react';

export interface TelemetryData {
  timestamp: number;
  status: 'NORMAL' | 'FALL_DETECTED';
  anomaly_score: number;
  threshold: number;
  fps: number;
  latency_total_ms: number;
  latency_stage1_ms: number;
  latency_stage2_ms: number;
  active_model_key: string;
  active_model_name: string;
  model_size: string;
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

const SEND_INTERVAL_MS = 100;
const FRAME_WIDTH = 640;
const FRAME_HEIGHT = 480;
const HISTORY_LENGTH = 50;

function resolveInitialBackendUrl(fallback: string): string {
  if (typeof window !== 'undefined' && window.location.hostname) {
    return `http://${window.location.hostname}:8000`;
  }
  return fallback;
}

export function useWebSocketStream(initialBackendUrl: string = 'http://localhost:8000') {
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [scoreHistory, setScoreHistory] = useState<number[]>([]);
  const [isConnected, setIsConnected] = useState<boolean>(false);
  const [cameraState, setCameraState] = useState<CameraState>('starting');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [alerts, setAlerts] = useState<FallAlert[]>([]);
  const [latestAlert, setLatestAlert] = useState<FallAlert | null>(null);
  const [backendUrl] = useState<string>(() => resolveInitialBackendUrl(initialBackendUrl));
  const [cameraAttempt, setCameraAttempt] = useState<number>(0);

  const wsBase = backendUrl.replace(/^http/, 'ws');

  useEffect(() => {
    let active = true;
    fetch(`${backendUrl}/api/events?limit=20`)
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (active && json?.events) setAlerts(json.events);
      })
      .catch((err) => {
        console.warn('Không thể nạp lịch sử sự kiện:', err);
      });

    return () => {
      active = false;
    };
  }, [backendUrl]);

  // Camera trình duyệt -> /ws/webcam-feed -> frame đã vẽ skeleton + telemetry thật
  useEffect(() => {
    let active = true;
    let stream: MediaStream | null = null;
    let ws: WebSocket | null = null;
    let sendTimer: ReturnType<typeof setInterval> | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let inFlight = false;
    let lastUrl: string | null = null;

    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    const canvas = document.createElement('canvas');
    canvas.width = FRAME_WIDTH;
    canvas.height = FRAME_HEIGHT;
    const ctx = canvas.getContext('2d');

    function connectFeed() {
      if (!active) return;
      ws = new WebSocket(`${wsBase}/ws/webcam-feed`);
      ws.binaryType = 'blob';

      ws.onopen = () => {
        if (active) setIsConnected(true);
      };

      ws.onmessage = (event) => {
        if (!active) return;
        if (event.data instanceof Blob) {
          const url = URL.createObjectURL(event.data);
          const old = lastUrl;
          lastUrl = url;
          setFrameUrl(url);
          if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
          return;
        }
        try {
          const data: TelemetryData = JSON.parse(event.data);
          inFlight = false;
          setTelemetry(data);
          if (typeof data.anomaly_score === 'number') {
            setScoreHistory((prev) => [...prev, data.anomaly_score].slice(-HISTORY_LENGTH));
          }
        } catch (err) {
          console.error('Lỗi parse telemetry:', err);
        }
      };

      ws.onclose = () => {
        inFlight = false;
        if (!active) return;
        setIsConnected(false);
        retryTimer = setTimeout(connectFeed, 2500);
      };

      ws.onerror = () => ws?.close();
    }

    async function start() {
      setCameraState('starting');
      setCameraError(null);
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error('Trình duyệt không cho truy cập camera (cần HTTPS hoặc localhost).');
        }
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: FRAME_WIDTH }, height: { ideal: FRAME_HEIGHT }, frameRate: { ideal: 25 } }
        });
        if (!active) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        video.srcObject = stream;
        await video.play();
        setCameraState('live');
        connectFeed();

        // Chỉ gửi frame mới khi backend đã trả kết quả frame trước để không dồn hàng đợi
        sendTimer = setInterval(() => {
          if (!ctx || inFlight || !ws || ws.readyState !== WebSocket.OPEN) return;
          if (video.videoWidth === 0) return;
          ctx.drawImage(video, 0, 0, FRAME_WIDTH, FRAME_HEIGHT);
          inFlight = true;
          canvas.toBlob(
            (blob) => {
              if (blob && ws && ws.readyState === WebSocket.OPEN) ws.send(blob);
              else inFlight = false;
            },
            'image/jpeg',
            0.75
          );
        }, SEND_INTERVAL_MS);
      } catch (err) {
        if (!active) return;
        setCameraState('error');
        setCameraError(err instanceof Error ? err.message : 'Không thể mở camera');
      }
    }

    start();

    return () => {
      active = false;
      if (sendTimer) clearInterval(sendTimer);
      if (retryTimer) clearTimeout(retryTimer);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
      stream?.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
      if (lastUrl) URL.revokeObjectURL(lastUrl);
      setIsConnected(false);
    };
  }, [wsBase, cameraAttempt]);

  // Cảnh báo té ngã đẩy từ Kafka consumer
  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    function connect() {
      if (!active) return;
      ws = new WebSocket(`${wsBase}/ws/alerts`);
      ws.onmessage = (event) => {
        try {
          const parsed = JSON.parse(event.data);
          if (parsed.type === 'NEW_FALL_ALERT' && parsed.data) {
            const item: FallAlert = parsed.data;
            setLatestAlert(item);
            setAlerts((prev) => [item, ...prev.filter((a) => a.event_id !== item.event_id)]);
          }
        } catch (err) {
          console.error('Lỗi parse alert:', err);
        }
      };
      ws.onclose = () => {
        if (active) retryTimer = setTimeout(connect, 2500);
      };
      ws.onerror = () => ws?.close();
    }

    connect();
    return () => {
      active = false;
      if (retryTimer) clearTimeout(retryTimer);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
  }, [wsBase]);

  const retryCamera = useCallback(() => setCameraAttempt((n) => n + 1), []);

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
    telemetry,
    scoreHistory,
    isConnected,
    cameraState,
    cameraError,
    alerts,
    latestAlert,
    backendUrl,
    retryCamera,
    acknowledgeAlert
  };
}
