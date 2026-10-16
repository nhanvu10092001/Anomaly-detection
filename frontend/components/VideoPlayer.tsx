'use client';

import React, { useState, useEffect, useRef } from 'react';
import { Video, RefreshCw, Eye, EyeOff } from 'lucide-react';
import { CameraState, TelemetryData } from '@/hooks/useWebSocketStream';

const SKELETON_PAIRS: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4],           // Đầu
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],  // Tay
  [5, 11], [6, 12], [11, 12],               // Thân
  [11, 13], [13, 15], [12, 14], [14, 16]    // Chân
];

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

interface InterpolatedTrack {
  track_id: number;
  status: 'NORMAL' | 'FALL_DETECTED';
  anomaly_score: number;
  buffer_len: number;
  prevBbox: [number, number, number, number];
  targetBbox: [number, number, number, number];
  prevKeypoints?: [number, number][];
  targetKeypoints?: [number, number][];
  updatedAt: number;
  lastSeenAt: number;
}

const INTERPOLATION_DURATION_MS = 100; // Chu kỳ 10 FPS (100ms) từ thiết bị Edge
const HOLD_GRACE_MS = 250;             // Giữ nguyên bbox cũ tối đa 250ms nếu hụt 1 nhịp

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function interpolateBbox(
  prev: [number, number, number, number],
  target: [number, number, number, number],
  t: number
): [number, number, number, number] {
  if (t >= 1) return target;
  return [
    lerp(prev[0], target[0], t),
    lerp(prev[1], target[1], t),
    lerp(prev[2], target[2], t),
    lerp(prev[3], target[3], t),
  ];
}

function interpolateKeypoints(
  prev: [number, number][] | undefined,
  target: [number, number][] | undefined,
  t: number
): [number, number][] | undefined {
  if (!target || target.length === 0) return prev;
  if (!prev || prev.length === 0 || t >= 1) return target;
  const len = Math.min(prev.length, target.length);
  const out: [number, number][] = [];
  for (let i = 0; i < len; i++) {
    const p0 = prev[i];
    const p1 = target[i];
    if (p0 && p1 && p0[0] > 0 && p0[1] > 0 && p1[0] > 0 && p1[1] > 0) {
      out.push([lerp(p0[0], p1[0], t), lerp(p0[1], p1[1], t)]);
    } else if (p1 && p1[0] > 0 && p1[1] > 0) {
      out.push([p1[0], p1[1]]);
    } else if (p0 && p0[0] > 0 && p0[1] > 0) {
      // Giữ nguyên khớp cũ nếu frame hiện tại tạm khuất khớp đó
      out.push([p0[0], p0[1]]);
    } else {
      out.push([0, 0]);
    }
  }
  return out;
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
  const isFall = status === 'FALL_DETECTED';
  const [currentTime, setCurrentTime] = useState<string>('');
  const [showSkeleton, setShowSkeleton] = useState<boolean>(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const tracksRef = useRef<Map<number, InterpolatedTrack>>(new Map());
  const stage0PresentRef = useRef<boolean>(true);

  const isLive = cameraState === 'live' && isConnected && telemetry?.camera_connected !== false;
  const deviceId = telemetry?.device_id || 'edge-cam-01';
  const stage0Idle = telemetry?.stage0_person_present === false && telemetry?.camera_connected !== false;

  useEffect(() => {
    const updateTime = () =>
      setCurrentTime(new Date().toLocaleTimeString('vi-VN', { hour12: false }));
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  // Cập nhật mục tiêu nội suy (10 Hz) mỗi khi nhận gói Telemetry mới từ Edge
  useEffect(() => {
    if (!telemetry) return;
    if (telemetry.stage0_person_present === false) {
      stage0PresentRef.current = false;
      tracksRef.current.clear();
      return;
    }

    stage0PresentRef.current = true;
    const now = performance.now();
    const map = tracksRef.current;
    const persons = telemetry.persons ?? [];
    const seenIds = new Set<number>();

    for (const p of persons) {
      if (!p.bbox || p.bbox.length !== 4) continue;
      const tid = p.track_id ?? 1;
      seenIds.add(tid);

      const existing = map.get(tid);
      if (existing) {
        const elapsed = now - existing.updatedAt;
        const t = Math.min(1, Math.max(0, elapsed / INTERPOLATION_DURATION_MS));
        const curBbox = interpolateBbox(existing.prevBbox, existing.targetBbox, t);
        const curKps = interpolateKeypoints(existing.prevKeypoints, existing.targetKeypoints, t);

        map.set(tid, {
          track_id: tid,
          status: p.status,
          anomaly_score: p.anomaly_score,
          buffer_len: p.buffer_len,
          prevBbox: curBbox,
          targetBbox: [...p.bbox] as [number, number, number, number],
          prevKeypoints: curKps,
          targetKeypoints: p.keypoints,
          updatedAt: now,
          lastSeenAt: now,
        });
      } else {
        const initialBbox = [...p.bbox] as [number, number, number, number];
        map.set(tid, {
          track_id: tid,
          status: p.status,
          anomaly_score: p.anomaly_score,
          buffer_len: p.buffer_len,
          prevBbox: initialBbox,
          targetBbox: initialBbox,
          prevKeypoints: p.keypoints,
          targetKeypoints: p.keypoints,
          updatedAt: now,
          lastSeenAt: now,
        });
      }
    }

    for (const [tid, tr] of map.entries()) {
      if (!seenIds.has(tid)) {
        if (now - tr.lastSeenAt > HOLD_GRACE_MS) {
          map.delete(tid);
        } else {
          // Giữ nguyên (hold) bbox hiện tại khi chờ nhịp kế tiếp
          const elapsed = now - tr.updatedAt;
          const t = Math.min(1, Math.max(0, elapsed / INTERPOLATION_DURATION_MS));
          const heldBbox = interpolateBbox(tr.prevBbox, tr.targetBbox, t);
          const heldKps = interpolateKeypoints(tr.prevKeypoints, tr.targetKeypoints, t);
          map.set(tid, {
            ...tr,
            prevBbox: heldBbox,
            targetBbox: heldBbox,
            prevKeypoints: heldKps,
            targetKeypoints: heldKps,
          });
        }
      }
    }
  }, [telemetry]);

  // Vòng lặp vẽ Canvas 60 FPS (requestAnimationFrame) nội suy mượt BBox & Keypoints
  useEffect(() => {
    let rafId: number;

    const renderLoop = (now: number) => {
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);

          if (showSkeleton && stage0PresentRef.current && tracksRef.current.size > 0) {
            for (const [tid, tr] of tracksRef.current.entries()) {
              if (now - tr.lastSeenAt > HOLD_GRACE_MS) {
                tracksRef.current.delete(tid);
                continue;
              }

              const elapsed = now - tr.updatedAt;
              const t = Math.min(1, Math.max(0, elapsed / INTERPOLATION_DURATION_MS));
              const bbox = interpolateBbox(tr.prevBbox, tr.targetBbox, t);
              const kps = interpolateKeypoints(tr.prevKeypoints, tr.targetKeypoints, t);

              const trackId = tr.track_id ?? 1;
              const personFall = tr.status === 'FALL_DETECTED';
              const baseColor = TRACK_PALETTE[(trackId - 1) % TRACK_PALETTE.length];
              const accentColor = personFall ? '#ef4444' : baseColor;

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

              const [x1, y1, x2, y2] = bbox;
              const w = x2 - x1;
              const h = y2 - y1;

              // Vẽ khung mảnh + nhấn 4 góc chuẩn NVR
              ctx.strokeStyle = personFall ? 'rgba(239, 68, 68, 0.55)' : 'rgba(255, 255, 255, 0.28)';
              ctx.lineWidth = 1;
              ctx.strokeRect(x1, y1, w, h);

              const cornerLen = Math.max(8, Math.min(16, Math.min(w, h) * 0.15));
              ctx.strokeStyle = accentColor;
              ctx.lineWidth = 2.5;
              ctx.beginPath();
              // Góc trên-trái
              ctx.moveTo(x1, y1 + cornerLen);
              ctx.lineTo(x1, y1);
              ctx.lineTo(x1 + cornerLen, y1);
              // Góc trên-phải
              ctx.moveTo(x2 - cornerLen, y1);
              ctx.lineTo(x2, y1);
              ctx.lineTo(x2, y1 + cornerLen);
              // Góc dưới-trái
              ctx.moveTo(x1, y2 - cornerLen);
              ctx.lineTo(x1, y2);
              ctx.lineTo(x1 + cornerLen, y2);
              // Góc dưới-phải
              ctx.moveTo(x2 - cornerLen, y2);
              ctx.lineTo(x2, y2);
              ctx.lineTo(x2, y2 - cornerLen);
              ctx.stroke();

              const statusTxt = personFall ? 'NGÃ' : 'Bình thường';
              const scoreTxt = typeof tr.anomaly_score === 'number' ? ` · ${tr.anomaly_score.toFixed(2)}` : '';
              const bufTxt = typeof tr.buffer_len === 'number' && tr.buffer_len < 30 ? ` (${tr.buffer_len}/30)` : '';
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
        }
      }
      rafId = requestAnimationFrame(renderLoop);
    };

    rafId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(rafId);
  }, [showSkeleton]);

  let placeholder = 'Đang kết nối luồng video từ thiết bị biên...';
  if (cameraState === 'error') placeholder = 'Chưa nhận được tín hiệu video từ camera thực tế';
  else if (isConnected && !frameUrl) placeholder = 'Đã kết nối. Đang chờ khung hình từ camera...';

  return (
    <div
      className={`bg-zinc-900 rounded-lg overflow-hidden border transition-colors flex flex-col ${
        isFall ? 'border-red-500' : 'border-zinc-800'
      }`}
    >
      {/* Thanh công cụ Camera phía trên (NVR Top Bar) */}
      <div className="px-3.5 py-2.5 bg-zinc-900 border-b border-zinc-800 flex flex-wrap items-center justify-between gap-2">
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
            {isLive ? 'LIVE · 640×480' : 'CHỜ TÍN HIỆU CAMERA'}
          </span>

          {isLive && stage0Idle && (
            <span className="px-2 py-0.5 rounded bg-zinc-800 text-zinc-400 border border-zinc-700 text-[11px] font-mono">
              Chế độ chờ (Không có người)
            </span>
          )}

          {isFall && (
            <span className="px-2 py-0.5 rounded bg-red-600 text-white text-[11px] font-semibold tracking-wide">
              PHÁT HIỆN NGÃ
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowSkeleton((s) => !s)}
            title="Ẩn/hiện khung xương và khung bám sát đối tượng"
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors cursor-pointer ${
              showSkeleton
                ? 'bg-zinc-800 border-zinc-600 text-zinc-100'
                : 'bg-zinc-950 border-zinc-800 text-zinc-500 hover:text-zinc-300'
            }`}
          >
            {showSkeleton ? <Eye className="w-3.5 h-3.5 text-emerald-400" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span>Khung xương</span>
          </button>

          <span className="pl-1 font-mono tabular-nums text-xs text-zinc-400">
            {currentTime || '--:--:--'}
          </span>
        </div>
      </div>

      {/* Khung hình Camera 4:3 */}
      <div className="relative w-full aspect-[4/3] max-h-[540px] bg-zinc-950 flex items-center justify-center overflow-hidden">
        {frameUrl && cameraState === 'live' ? (
          <div className="relative w-full h-full flex items-center justify-center bg-black">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={frameUrl}
              alt="Luồng camera trực tiếp"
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
          <div className="flex flex-col items-center justify-center gap-3 text-zinc-500 py-16 px-6 text-center">
            <div className="p-3.5 rounded-lg bg-zinc-900 border border-zinc-800">
              <Video className="w-8 h-8 text-zinc-600" />
            </div>
            <p className="text-sm text-zinc-400">{placeholder}</p>
            {cameraError && <p className="text-xs text-red-400 max-w-md">{cameraError}</p>}
            <button
              type="button"
              onClick={onRetryCamera}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-zinc-700 bg-zinc-900 text-xs font-medium text-zinc-200 hover:bg-zinc-800 transition-colors cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Kết nối lại
            </button>
          </div>
        )}
      </div>

      {/* Thanh thông tin chân Camera (NVR Footer Status) */}
      <div className="px-3.5 py-2 bg-zinc-900 border-t border-zinc-800 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
        <div className="flex items-center gap-4">
          <span>
            Số người trong vùng ngắm:{' '}
            <strong className="font-mono tabular-nums text-zinc-200">
              {telemetry?.person_count ?? 0}
            </strong>
          </span>
          {telemetry?.stage0_prob !== undefined && (
            <span className="hidden sm:inline">
              Xác suất có người (Stage 0):{' '}
              <span className="font-mono tabular-nums text-zinc-300">
                {(telemetry.stage0_prob * 100).toFixed(0)}%
              </span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-3 font-mono tabular-nums">
          <span>
            Tốc độ luồng:{' '}
            <strong className="text-zinc-200">
              {fps !== undefined ? `${fps.toFixed(1)} FPS` : '-- FPS'}
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}

