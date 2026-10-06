'use client';

import { useState, useEffect, useRef, useCallback } from 'react';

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
  is_synthetic: boolean;
  device_id?: string;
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

export function useWebSocketStream(initialBackendUrl: string = 'http://localhost:8000') {
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [scoreHistory, setScoreHistory] = useState<number[]>([]);
  const [isConnected, setIsConnected] = useState<boolean>(false);
  const [alerts, setAlerts] = useState<FallAlert[]>([]);
  const [latestAlert, setLatestAlert] = useState<FallAlert | null>(null);
  const [backendUrl, setBackendUrl] = useState<string>(initialBackendUrl);

  const videoWsRef = useRef<WebSocket | null>(null);
  const telemetryWsRef = useRef<WebSocket | null>(null);
  const previousUrlRef = useRef<string | null>(null);

  // Xác định địa chỉ backend theo hostname hiện tại
  useEffect(() => {
    if (typeof window !== 'undefined') {
      const host = window.location.hostname || 'localhost';
      setBackendUrl(`http://${host}:8000`);
    }
  }, []);

  const wsBase = backendUrl.replace(/^http/, 'ws');

  // Nạp lịch sử sự kiện từ REST API ban đầu
  const fetchEventHistory = useCallback(async () => {
    try {
      const res = await fetch(`${backendUrl}/api/events?limit=20`);
      if (res.ok) {
        const json = await res.json();
        if (json.events) {
          setAlerts(json.events);
        }
      }
    } catch (err) {
      console.warn('Không thể nạp lịch sử sự kiện:', err);
    }
  }, [backendUrl]);

  useEffect(() => {
    fetchEventHistory();
  }, [fetchEventHistory]);

  useEffect(() => {
    let isMounted = true;
    let retryTimer: NodeJS.Timeout | null = null;

    function connectSockets() {
      if (!isMounted) return;

      // 1. Kênh WebSocket Video (/ws/video)
      try {
        const videoWs = new WebSocket(`${wsBase}/ws/video`);
        videoWs.binaryType = 'blob';
        videoWsRef.current = videoWs;

        videoWs.onopen = () => {
          if (isMounted) setIsConnected(true);
        };

        videoWs.onmessage = (event) => {
          if (event.data instanceof Blob) {
            const newUrl = URL.createObjectURL(event.data);
            const oldUrl = previousUrlRef.current;
            previousUrlRef.current = newUrl;
            if (isMounted) setFrameUrl(newUrl);

            // Thu hồi URL cũ sau 1s để trình duyệt render xong
            if (oldUrl) {
              setTimeout(() => {
                URL.revokeObjectURL(oldUrl);
              }, 1000);
            }
          }
        };

        videoWs.onclose = () => {
          if (isMounted) {
            setIsConnected(false);
            if (!retryTimer) {
              retryTimer = setTimeout(connectSockets, 2500);
            }
          }
        };

        videoWs.onerror = () => {
          videoWs.close();
        };
      } catch (err) {
        console.warn('Lỗi kết nối video socket:', err);
      }

      // 2. Kênh WebSocket Telemetry & Kafka Alert Push (/ws/telemetry)
      try {
        const telemetryWs = new WebSocket(`${wsBase}/ws/telemetry`);
        telemetryWsRef.current = telemetryWs;

        telemetryWs.onmessage = (event) => {
          try {
            const parsed = JSON.parse(event.data);

            // Gói tin cảnh báo té ngã từ Kafka Worker
            if (parsed.type === 'NEW_FALL_ALERT' && parsed.data) {
              const alertItem: FallAlert = parsed.data;
              if (isMounted) {
                setLatestAlert(alertItem);
                setAlerts((prev) => [alertItem, ...prev.filter(a => a.event_id !== alertItem.event_id)]);
              }
              return;
            }

            // Gói tin Telemetry thông thường
            const data: TelemetryData = parsed;
            if (isMounted) {
              setTelemetry(data);
              if (typeof data.anomaly_score === 'number') {
                setScoreHistory((prev) => {
                  const next = [...prev, data.anomaly_score];
                  return next.length > 50 ? next.slice(next.length - 50) : next;
                });
              }
            }
          } catch (err) {
            console.error('Lỗi parse socket data:', err);
          }
        };

        telemetryWs.onerror = () => {
          telemetryWs.close();
        };
      } catch (err) {
        console.warn('Lỗi kết nối telemetry socket:', err);
      }
    }

    connectSockets();

    return () => {
      isMounted = false;
      if (retryTimer) clearTimeout(retryTimer);
      if (videoWsRef.current) videoWsRef.current.close();
      if (telemetryWsRef.current) telemetryWsRef.current.close();
      if (previousUrlRef.current) {
        URL.revokeObjectURL(previousUrlRef.current);
      }
    };
  }, [wsBase]);

  const switchModel = useCallback((modelKey: string) => {
    if (telemetryWsRef.current && telemetryWsRef.current.readyState === WebSocket.OPEN) {
      telemetryWsRef.current.send(JSON.stringify({
        command: 'SWITCH_MODEL',
        model: modelKey
      }));
    }
  }, []);

  const triggerFall = useCallback((duration: number = 3.5) => {
    if (telemetryWsRef.current && telemetryWsRef.current.readyState === WebSocket.OPEN) {
      telemetryWsRef.current.send(JSON.stringify({
        command: 'SIMULATE_FALL',
        duration: duration
      }));
    }
  }, []);

  const acknowledgeAlert = useCallback(async (eventId: string) => {
    try {
      const res = await fetch(`${backendUrl}/api/events/${eventId}/acknowledge`, { method: 'POST' });
      if (res.ok) {
        setAlerts((prev) =>
          prev.map((a) => (a.event_id === eventId ? { ...a, acknowledged: true } : a))
        );
        if (latestAlert?.event_id === eventId) {
          setLatestAlert(null);
        }
      }
    } catch (err) {
      console.error('Lỗi xác nhận alert:', err);
    }
  }, [backendUrl, latestAlert]);

  return {
    frameUrl,
    telemetry,
    scoreHistory,
    isConnected,
    alerts,
    latestAlert,
    backendUrl,
    switchModel,
    triggerFall,
    acknowledgeAlert
  };
}
