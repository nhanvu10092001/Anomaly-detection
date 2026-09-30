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
}

export function useWebSocketStream(backendUrl: string = 'http://localhost:8000') {
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [scoreHistory, setScoreHistory] = useState<number[]>([]);
  const [isConnected, setIsConnected] = useState<boolean>(false);

  const videoWsRef = useRef<WebSocket | null>(null);
  const telemetryWsRef = useRef<WebSocket | null>(null);
  const previousUrlRef = useRef<string | null>(null);

  // Chuyển http:// sang ws://
  const wsBase = backendUrl.replace(/^http/, 'ws');

  useEffect(() => {
    let isMounted = true;

    // 1. Kênh WebSocket Video (/ws/video)
    const videoWs = new WebSocket(`${wsBase}/ws/video`);
    videoWs.binaryType = 'blob';
    videoWsRef.current = videoWs;

    videoWs.onopen = () => {
      if (isMounted) setIsConnected(true);
    };

    videoWs.onmessage = (event) => {
      if (event.data instanceof Blob) {
        const newUrl = URL.createObjectURL(event.data);
        if (previousUrlRef.current) {
          URL.revokeObjectURL(previousUrlRef.current);
        }
        previousUrlRef.current = newUrl;
        if (isMounted) setFrameUrl(newUrl);
      }
    };

    videoWs.onclose = () => {
      if (isMounted) setIsConnected(false);
    };

    // 2. Kênh WebSocket Telemetry (/ws/telemetry)
    const telemetryWs = new WebSocket(`${wsBase}/ws/telemetry`);
    telemetryWsRef.current = telemetryWs;

    telemetryWs.onmessage = (event) => {
      try {
        const data: TelemetryData = JSON.parse(event.data);
        if (isMounted) {
          setTelemetry(data);
          setScoreHistory((prev) => {
            const next = [...prev, data.anomaly_score];
            return next.length > 50 ? next.slice(next.length - 50) : next;
          });
        }
      } catch (err) {
        console.error('Lỗi parse telemetry:', err);
      }
    };

    return () => {
      isMounted = false;
      videoWs.close();
      telemetryWs.close();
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

  const triggerFall = useCallback((duration: number = 3.0) => {
    if (telemetryWsRef.current && telemetryWsRef.current.readyState === WebSocket.OPEN) {
      telemetryWsRef.current.send(JSON.stringify({
        command: 'SIMULATE_FALL',
        duration: duration
      }));
    }
  }, []);

  return {
    frameUrl,
    telemetry,
    scoreHistory,
    isConnected,
    switchModel,
    triggerFall
  };
}
