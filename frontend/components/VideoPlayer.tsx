'use client';

import React, { useState, useEffect, useRef } from 'react';
import { Video, AlertTriangle, ShieldCheck, RefreshCw, Eye, EyeOff, Zap } from 'lucide-react';
import { CameraState, TelemetryData } from '@/hooks/useWebSocketStream';

const SKELETON_PAIRS: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4],           // Mặt
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],  // Tay
  [5, 11], [6, 12], [11, 12],               // Thân
  [11, 13], [13, 15], [12, 14], [14, 16]    // Chân
];

const TRACK_PALETTE = [
  '#73e600', // ID 1: Xanh lục ngọc
  '#00beff', // ID 2: Xanh dương sáng
  '#ff82c8', // ID 3: Tím hồng
  '#ffd700', // ID 4: Vàng cam
  '#50e6ff'  // ID 5: Xanh lơ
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
  onSimulateFall?: () => void;
}

export default function VideoPlayer({
  frameUrl,
  telemetry,
  status,
  isConnected,
  cameraState,
  cameraError,
  fps,
  onRetryCamera,
  onSimulateFall
}: VideoPlayerProps) {
  const isFall = status === 'FALL_DETECTED';
  const [currentTime, setCurrentTime] = useState<string>('');
  const [showSkeleton, setShowSkeleton] = useState<boolean>(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isLive = cameraState === 'live' && isConnected;

  useEffect(() => {
    const updateTime = () => setCurrentTime(new Date().toLocaleTimeString('vi-VN', { hour12: false }));
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  // Client-Side Skeleton & Multi-Person Bounding Box Rendering trên HTML5 Canvas (640x480)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!showSkeleton || !telemetry) return;

    if (telemetry.stage0_person_present === false) {
      const prob = (telemetry.stage0_prob ?? 0).toFixed(2);
      const banner = `STAGE 0 GATE: NO PERSON (p=${prob}) - POSE & MODEL 2 SKIPPED`;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.fillRect(10, 52, 520, 32);
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.6)';
      ctx.lineWidth = 1;
      ctx.strokeRect(10, 52, 520, 32);
      ctx.font = 'bold 13px monospace';
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText(banner, 20, 73);
      return;
    }

    const persons = telemetry.persons ?? [];
    for (const p of persons) {
      const trackId = p.track_id ?? 1;
      const personFall = p.status === 'FALL_DETECTED';
      const baseColor = TRACK_PALETTE[(trackId - 1) % TRACK_PALETTE.length];
      const lineColor = personFall ? '#ef4444' : baseColor;
      const jointColor = personFall ? '#facc15' : '#00dcff';
      const boxColor = personFall ? '#ef4444' : baseColor;

      const kps = p.keypoints;
      if (kps && kps.length > 0) {
        ctx.strokeStyle = lineColor;
        ctx.lineWidth = 3;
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
            ctx.arc(pt[0], pt[1], 5, 0, Math.PI * 2);
            ctx.fillStyle = jointColor;
            ctx.fill();
            ctx.lineWidth = 1.2;
            ctx.strokeStyle = '#020617';
            ctx.stroke();
          }
        }
      }

      if (p.bbox && p.bbox.length === 4) {
        const [x1, y1, x2, y2] = p.bbox;
        ctx.strokeStyle = boxColor;
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const statusTxt = personFall ? 'FALL DETECTED' : 'NORMAL';
        const scoreTxt = typeof p.anomaly_score === 'number' ? ` (${p.anomaly_score.toFixed(2)})` : '';
        const bufTxt = typeof p.buffer_len === 'number' && p.buffer_len < 30 ? ` [${p.buffer_len}/30]` : '';
        const label = `ID #${trackId}: ${statusTxt}${scoreTxt}${bufTxt}`;

        ctx.font = 'bold 13px monospace';
        const textWidth = ctx.measureText(label).width;
        const boxH = 22;
        const topY = Math.max(boxH + 4, y1);

        ctx.fillStyle = personFall ? 'rgba(220, 38, 38, 0.92)' : 'rgba(20, 130, 60, 0.9)';
        ctx.fillRect(x1, topY - boxH, textWidth + 14, boxH);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, x1 + 7, topY - 6);
      }
    }
  }, [telemetry, showSkeleton, frameUrl]);

  let placeholder = 'Đang kết nối luồng camera từ thiết bị Edge (/ws/video)...';
  if (cameraState === 'error') placeholder = 'Không thể nhận luồng video từ thiết bị Edge';
  else if (isConnected && !frameUrl) placeholder = 'Đang chờ khung hình đầu tiên từ Edge AI Node...';

  return (
    <div
      className={`relative w-full aspect-[4/3] max-h-[560px] bg-slate-950 rounded-2xl overflow-hidden border-2 transition-all duration-300 flex flex-col items-center justify-center shadow-2xl ${
        isFall
          ? 'border-rose-500 shadow-[0_0_50px_rgba(244,63,94,0.45)] ring-4 ring-rose-500/20 animate-pulse'
          : 'border-slate-800/90 shadow-slate-950/90'
      }`}
    >
      <div className="absolute top-4 left-4 z-20 flex flex-wrap items-center gap-2">
        <span
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-mono font-semibold backdrop-blur-md border ${
            isLive
              ? 'bg-slate-900/85 text-emerald-400 border-emerald-500/40 shadow-sm'
              : 'bg-rose-950/85 text-rose-300 border-rose-500/40'
          }`}
        >
          <span className={`w-2 h-2 rounded-full ${isLive ? 'bg-emerald-400 animate-ping' : 'bg-rose-500'}`} />
          {isLive ? 'EDGE CAM • LIVE' : 'EDGE CAM • ĐANG KẾT NỐI'}
        </span>

        {isFall ? (
          <span className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-bold bg-rose-600 text-white border border-rose-400 backdrop-blur-md shadow-lg shadow-rose-950 animate-bounce font-mono">
            <AlertTriangle className="w-3.5 h-3.5" />
            CRITICAL: FALL DETECTED
          </span>
        ) : (
          isLive && (
            <span className="hidden sm:flex items-center gap-1 px-2.5 py-1.5 rounded-full text-[11px] font-mono bg-slate-900/80 text-cyan-400 border border-cyan-800/40 backdrop-blur-md">
              <ShieldCheck className="w-3 h-3 text-cyan-400" />
              CLIENT CANVAS OVERLAY
            </span>
          )
        )}
      </div>

      <div className="absolute top-4 right-4 z-20 flex items-center gap-2 font-mono text-xs">
        {onSimulateFall && (
          <button
            onClick={onSimulateFall}
            title="Kích hoạt kịch bản té ngã thực tế trên thiết bị Edge"
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-full bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-300 transition-colors cursor-pointer"
          >
            <Zap className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Mô phỏng ngã</span>
          </button>
        )}

        <button
          onClick={() => setShowSkeleton((s) => !s)}
          title="Bật/Tắt lớp vẽ khung xương trên Canvas trình duyệt"
          className={`flex items-center gap-1 px-2.5 py-1.5 rounded-full backdrop-blur-md border transition-colors cursor-pointer ${
            showSkeleton
              ? 'bg-cyan-500/20 border-cyan-500/40 text-cyan-300'
              : 'bg-slate-900/80 border-slate-700 text-slate-400'
          }`}
        >
          {showSkeleton ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          <span className="hidden sm:inline">{showSkeleton ? 'Skeleton: ON' : 'Skeleton: OFF'}</span>
        </button>

        <span className="px-2.5 py-1.5 rounded-full bg-slate-900/80 backdrop-blur-md border border-slate-800 text-slate-200">
          {currentTime || '--:--:--'}
        </span>
      </div>

      {isLive && fps !== undefined && (
        <div className="absolute bottom-3 left-3 right-3 z-20 flex justify-between items-center text-[10px] font-mono text-cyan-400/90 pointer-events-none">
          <span className="bg-slate-950/75 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-800/60 text-slate-300">
            Người trong khung hình: {telemetry?.person_count ?? 0}
          </span>
          <span className="bg-slate-950/75 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-800/60">
            {fps.toFixed(1)} FPS
          </span>
        </div>
      )}

      {frameUrl && cameraState === 'live' ? (
        <div className="relative w-full h-full flex items-center justify-center">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={frameUrl}
            alt="Luồng camera trực tiếp từ Edge"
            className="w-full h-full object-contain select-none pointer-events-none"
          />
          <canvas
            ref={canvasRef}
            width={640}
            height={480}
            className="absolute inset-0 w-full h-full object-contain pointer-events-none"
          />
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center gap-3 text-slate-500 py-16 px-6 text-center">
          <div className="p-4 rounded-full bg-slate-900 border border-slate-800 shadow-inner">
            <Video className={`w-10 h-10 text-slate-600 ${cameraState === 'error' ? '' : 'animate-pulse'}`} />
          </div>
          <p className="text-sm font-medium text-slate-400">{placeholder}</p>
          {cameraError && <p className="text-xs text-rose-400 max-w-md">{cameraError}</p>}
          <button
            onClick={onRetryCamera}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-full border border-slate-700 bg-slate-900 text-xs font-semibold text-slate-200 hover:bg-slate-800 hover:text-cyan-300 transition-colors cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Kết nối lại
          </button>
        </div>
      )}
    </div>
  );
}
