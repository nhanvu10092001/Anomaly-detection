'use client';

import React, { useState, useEffect } from 'react';
import { Video, AlertTriangle, ShieldCheck, RefreshCw } from 'lucide-react';
import { CameraState } from '@/hooks/useWebSocketStream';

interface VideoPlayerProps {
  frameUrl: string | null;
  status: 'NORMAL' | 'FALL_DETECTED';
  isConnected: boolean;
  cameraState: CameraState;
  cameraError: string | null;
  fps?: number;
  onRetryCamera: () => void;
}

export default function VideoPlayer({
  frameUrl,
  status,
  isConnected,
  cameraState,
  cameraError,
  fps,
  onRetryCamera
}: VideoPlayerProps) {
  const isFall = status === 'FALL_DETECTED';
  const [currentTime, setCurrentTime] = useState<string>('');
  const isLive = cameraState === 'live' && isConnected;

  useEffect(() => {
    const updateTime = () => setCurrentTime(new Date().toLocaleTimeString('vi-VN', { hour12: false }));
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  let placeholder = 'Đang mở camera...';
  if (cameraState === 'error') placeholder = 'Không thể truy cập camera';
  else if (cameraState === 'live' && !isConnected) placeholder = 'Đang kết nối tới backend (/ws/webcam-feed)...';
  else if (cameraState === 'live') placeholder = 'Đang chờ khung hình đầu tiên từ backend...';

  return (
    <div
      className={`relative w-full aspect-[4/3] max-h-[560px] bg-slate-950 rounded-2xl overflow-hidden border-2 transition-all duration-300 flex flex-col items-center justify-center shadow-2xl ${
        isFall
          ? 'border-rose-500 shadow-[0_0_50px_rgba(244,63,94,0.45)] ring-4 ring-rose-500/20 animate-pulse'
          : 'border-slate-800/90 shadow-slate-950/90'
      }`}
    >
      <div className="absolute top-4 left-4 z-10 flex flex-wrap items-center gap-2">
        <span
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-mono font-semibold backdrop-blur-md border ${
            isLive
              ? 'bg-slate-900/85 text-emerald-400 border-emerald-500/40 shadow-sm'
              : 'bg-rose-950/85 text-rose-300 border-rose-500/40'
          }`}
        >
          <span className={`w-2 h-2 rounded-full ${isLive ? 'bg-emerald-400 animate-ping' : 'bg-rose-500'}`} />
          {isLive ? 'WEBCAM • LIVE' : cameraState === 'error' ? 'WEBCAM • LỖI' : 'WEBCAM • ĐANG KẾT NỐI'}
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
              MONITORING
            </span>
          )
        )}
      </div>

      <div className="absolute top-4 right-4 z-10 flex items-center gap-2 font-mono text-xs">
        <span className="px-2.5 py-1.5 rounded-full bg-slate-900/80 backdrop-blur-md border border-slate-800 text-slate-200">
          {currentTime || '--:--:--'}
        </span>
      </div>

      {isLive && fps !== undefined && (
        <div className="absolute bottom-3 left-3 right-3 z-10 flex justify-end items-center text-[10px] font-mono text-cyan-400/90 pointer-events-none">
          <span className="bg-slate-950/75 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-800/60">
            {fps.toFixed(1)} FPS
          </span>
        </div>
      )}

      {frameUrl && cameraState === 'live' ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={frameUrl}
          alt="Luồng camera trực tiếp"
          className="w-full h-full object-contain select-none pointer-events-none"
        />
      ) : (
        <div className="flex flex-col items-center justify-center gap-3 text-slate-500 py-16 px-6 text-center">
          <div className="p-4 rounded-full bg-slate-900 border border-slate-800 shadow-inner">
            <Video className={`w-10 h-10 text-slate-600 ${cameraState === 'error' ? '' : 'animate-pulse'}`} />
          </div>
          <p className="text-sm font-medium text-slate-400">{placeholder}</p>
          {cameraState === 'error' && (
            <>
              {cameraError && <p className="text-xs text-rose-400 max-w-md">{cameraError}</p>}
              <button
                onClick={onRetryCamera}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-full border border-slate-700 bg-slate-900 text-xs font-semibold text-slate-200 hover:bg-slate-800 hover:text-cyan-300 transition-colors cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Thử lại
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
