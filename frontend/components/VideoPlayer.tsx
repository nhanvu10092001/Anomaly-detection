'use client';

import React, { useState, useEffect, useRef } from 'react';
import { Video, RefreshCw, Eye, EyeOff, VideoOff, RotateCcw } from 'lucide-react';
import { CameraState, TelemetryData } from '@/hooks/useWebSocketStream';
import { useI18n } from '@/lib/preferences';

const SKELETON_PAIRS: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4],           // Đầu
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],  // Tay
  [5, 11], [6, 12], [11, 12],               // Thân
  [11, 13], [13, 15], [12, 14], [14, 16]    // Chân
];

type VideoSize = 'S' | 'M' | 'L';
const VIDEO_MAX_WIDTH: Record<VideoSize, string> = { S: '420px', M: '560px', L: '100%' };

const TRACK_PALETTE = [
  '#10b981', // ID 1: Emerald
  '#3b82f6', // ID 2: Blue
  '#f59e0b', // ID 3: Amber
  '#a855f7', // ID 4: Purple
  '#06b6d4'  // ID 5: Cyan
];

interface VideoPlayerProps {
  frameUrl: string | null;
  telemetry?: TelemetryData | null;
  status: 'NORMAL' | 'FALL_DETECTED';
  isConnected: boolean;
  cameraState: CameraState;
  cameraError: string | null;
  fps?: number;
  onRetryCamera: () => void;
}

export default function VideoPlayer({
  frameUrl,
  telemetry,
  status,
  isConnected,
  cameraState,
  cameraError,
  fps,
  onRetryCamera
}: VideoPlayerProps) {
  const { t, locale } = useI18n();
  const isFall = status === 'FALL_DETECTED';
  const [currentTime, setCurrentTime] = useState<string>('');
  const [showSkeleton, setShowSkeleton] = useState<boolean>(true);
  const [size, setSizeState] = useState<VideoSize>('L');

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem('aiot.videoSize');
      if (saved === 'S' || saved === 'M' || saved === 'L') setSizeState(saved);
    } catch { /* bỏ qua */ }
  }, []);

  const setSize = (v: VideoSize) => {
    setSizeState(v);
    try { window.localStorage.setItem('aiot.videoSize', v); } catch { /* bỏ qua */ }
  };

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isLive = cameraState === 'live' && isConnected && telemetry?.camera_connected !== false;
  const deviceId = telemetry?.device_id || 'edge-cam-01';
  const stage0Idle = telemetry?.stage0_person_present === false && telemetry?.camera_connected !== false;

  useEffect(() => {
    const updateTime = () =>
      setCurrentTime(new Date().toLocaleTimeString(locale, { hour12: false }));
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, [locale]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!showSkeleton || !telemetry || telemetry.stage0_person_present === false) {
      return;
    }

    const persons = telemetry.persons ?? [];
    for (const p of persons) {
      const trackId = p.track_id ?? 1;
      const personFall = p.status === 'FALL_DETECTED';
      const baseColor = TRACK_PALETTE[(trackId - 1) % TRACK_PALETTE.length];
      const accentColor = personFall ? '#ef4444' : baseColor;

      const kps = p.keypoints;
      if (kps && kps.length > 0) {
        ctx.strokeStyle = accentColor;
        ctx.lineWidth = 2;
        ctx.lineCap = 'round';
        for (const [i1, i2] of SKELETON_PAIRS) {
          const pt1 = kps[i1];
          const pt2 = kps[i2];
          if (pt1 && pt2 && pt1[0] > 0 && pt1[1] > 0 && pt2[0] > 0 && pt2[1] > 0) {
            ctx.beginPath();
            ctx.moveTo(pt1[0], pt1[1]);
            ctx.lineTo(pt2[0], pt2[1]);
            ctx.stroke();
          }
        }

        for (let i = 0; i < Math.min(17, kps.length); i++) {
          const pt = kps[i];
          if (pt && pt[0] > 0 && pt[1] > 0) {
            ctx.beginPath();
            ctx.arc(pt[0], pt[1], 3.5, 0, Math.PI * 2);
            ctx.fillStyle = personFall ? '#fca5a5' : '#ffffff';
            ctx.fill();
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = accentColor;
            ctx.stroke();
          }
        }
      }

      if (p.bbox && p.bbox.length === 4) {
        const [x1, y1, x2, y2] = p.bbox;
        const w = x2 - x1;
        const h = y2 - y1;

        ctx.strokeStyle = personFall ? 'rgba(239, 68, 68, 0.55)' : 'rgba(255, 255, 255, 0.28)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x1, y1, w, h);

        const cornerLen = Math.max(8, Math.min(16, Math.min(w, h) * 0.15));
        ctx.strokeStyle = accentColor;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(x1, y1 + cornerLen);
        ctx.lineTo(x1, y1);
        ctx.lineTo(x1 + cornerLen, y1);
        ctx.moveTo(x2 - cornerLen, y1);
        ctx.lineTo(x2, y1);
        ctx.lineTo(x2, y1 + cornerLen);
        ctx.moveTo(x1, y2 - cornerLen);
        ctx.lineTo(x1, y2);
        ctx.lineTo(x1 + cornerLen, y2);
        ctx.moveTo(x2 - cornerLen, y2);
        ctx.lineTo(x2, y2);
        ctx.lineTo(x2, y2 - cornerLen);
        ctx.stroke();

        const statusTxt = personFall ? t('NGÃ') : t('Bình thường');
        const scoreTxt = typeof p.anomaly_score === 'number' ? ` · ${p.anomaly_score.toFixed(2)}` : '';
        const bufTxt = typeof p.buffer_len === 'number' && p.buffer_len < 30 ? ` (${p.buffer_len}/30)` : '';
        const label = `#${trackId} ${statusTxt}${scoreTxt}${bufTxt}`;

        ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, monospace';
        const textWidth = ctx.measureText(label).width;
        const boxH = 22;
        const boxW = textWidth + 16;
        const topY = Math.max(boxH + 4, y1);

        ctx.fillStyle = personFall ? 'rgba(185, 28, 28, 0.92)' : 'rgba(9, 9, 11, 0.86)';
        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
          ctx.roundRect(x1, topY - boxH - 2, boxW, boxH, 4);
        } else {
          ctx.rect(x1, topY - boxH - 2, boxW, boxH);
        }
        ctx.fill();

        ctx.strokeStyle = accentColor;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = '#f4f4f5';
        ctx.fillText(label, x1 + 8, topY - 7);
      }
    }
  }, [telemetry, showSkeleton, frameUrl, t]);

  return (
    <div
      style={{ maxWidth: VIDEO_MAX_WIDTH[size] }}
      className={`w-full h-full mx-auto bg-zinc-900 rounded-lg overflow-hidden border transition-colors flex flex-col min-h-0 ${
        isFall ? 'border-red-500' : 'border-zinc-800'
      }`}
    >
      {/* Thanh công cụ Camera phía trên */}
      <div className="px-3.5 py-2 bg-zinc-900 border-b border-zinc-800 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-zinc-200">
            <span
              className={`w-2 h-2 rounded-full ${
                isLive ? 'bg-emerald-500' : 'bg-red-500'
              }`}
            />
            <span className="font-mono font-semibold uppercase">{deviceId}</span>
          </span>

          <span className="text-zinc-700">|</span>

          <span className="text-xs text-zinc-400 font-mono tabular-nums">
            {isLive ? 'LIVE · 640×480' : t('CHỜ TÍN HIỆU CAMERA')}
          </span>

          {isLive && stage0Idle && (
            <span className="px-2 py-0.5 rounded bg-zinc-800 text-zinc-400 border border-zinc-700 text-[11px] font-mono">
              {t('Chế độ chờ (Không có người)')}
            </span>
          )}

          {isFall && (
            <span className="px-2 py-0.5 rounded bg-red-600 text-white text-[11px] font-semibold tracking-wide">
              {t('PHÁT HIỆN NGÃ')}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div role="group" aria-label={t('Cỡ khung video')} className="inline-flex rounded-md border border-zinc-800 bg-zinc-950 p-0.5">
            {(['S', 'M', 'L'] as VideoSize[]).map((v) => (
              <button
                key={v}
                type="button"
                onClick={() => setSize(v)}
                aria-pressed={size === v}
                title={`${t('Cỡ khung video')}: ${v}`}
                className={`px-2 py-0.5 rounded text-[11px] font-mono font-semibold cursor-pointer transition-colors ${
                  size === v ? 'bg-zinc-700 text-zinc-50' : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                {v}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowSkeleton((s) => !s)}
            title={t('Ẩn/hiện khung xương và khung bám sát đối tượng')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors cursor-pointer ${
              showSkeleton
                ? 'bg-zinc-800 border-zinc-600 text-zinc-100'
                : 'bg-zinc-950 border-zinc-800 text-zinc-500 hover:text-zinc-300'
            }`}
          >
            {showSkeleton ? <Eye className="w-3.5 h-3.5 text-emerald-400" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span>{t('Khung xương')}</span>
          </button>

          <span className="pl-1 font-mono tabular-nums text-xs text-zinc-400">
            {currentTime || '--:--:--'}
          </span>
        </div>
      </div>

      <div className="relative w-full flex-1 min-h-[400px] bg-zinc-950 flex items-center justify-center overflow-hidden">
        {frameUrl && cameraState === 'live' ? (
          <div className="relative w-full h-full flex items-center justify-center bg-black">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={frameUrl}
              alt={t('Luồng camera trực tiếp')}
              className="max-w-full max-h-full object-contain select-none pointer-events-none"
            />
            <canvas
              ref={canvasRef}
              width={640}
              height={480}
              className="absolute inset-0 w-full h-full object-contain pointer-events-none"
            />
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center gap-3 text-zinc-500 py-8 px-6 text-center">
            {!isConnected ? (
              <>
                <VideoOff className="w-10 h-10 text-zinc-600" />
                <p className="text-xs font-medium text-zinc-400">
                  {cameraError ? t(cameraError) : t('Đang kết nối luồng video từ thiết bị biên...')}
                </p>
                {onRetryCamera && (
                  <button
                    type="button"
                    onClick={onRetryCamera}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 text-xs text-zinc-200 transition-colors border border-zinc-700 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    {t('Kết nối lại')}
                  </button>
                )}
              </>
            ) : (
              <>
                <div className="p-3.5 rounded-lg bg-zinc-900 border border-zinc-800">
                  <Video className="w-8 h-8 text-zinc-600" />
                </div>
                <p className="text-sm text-zinc-400">{t('Đang chờ tín hiệu camera...')}</p>
                {cameraError && <p className="text-xs text-red-400 max-w-md">{t(cameraError)}</p>}
                <button
                  type="button"
                  onClick={onRetryCamera}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-zinc-700 bg-zinc-900 text-xs font-medium text-zinc-200 hover:bg-zinc-800 transition-colors cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  {t('Kết nối lại')}
                </button>
              </>
            )}
          </div>
        )}
      </div>

      {/* Thanh thông tin chân Camera */}
      <div className="px-3.5 py-1.5 bg-zinc-900 border-t border-zinc-800 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400 shrink-0">
        <div className="flex items-center gap-4">
          <span>
            {t('Số người trong vùng ngắm:')}{' '}
            <strong className="font-mono tabular-nums text-zinc-200">
              {telemetry?.person_count ?? 0}
            </strong>
          </span>
          {telemetry?.stage0_prob !== undefined && (
            <span className="hidden sm:inline">
              {t('Xác suất có người (Stage 0):')}{' '}
              <span className="font-mono tabular-nums text-zinc-300">
                {(telemetry.stage0_prob * 100).toFixed(0)}%
              </span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-3 font-mono tabular-nums">
          <span>
            {t('Tốc độ luồng:')}{' '}
            <strong className="text-zinc-200">
              {fps !== undefined ? `${fps.toFixed(1)} FPS` : '-- FPS'}
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}