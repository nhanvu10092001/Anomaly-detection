'use client';

import React, { useState, useEffect } from 'react';
import { Video, AlertTriangle, ShieldCheck, Radio } from 'lucide-react';

interface VideoPlayerProps {
  frameUrl: string | null;
  status: 'NORMAL' | 'FALL_DETECTED';
  isConnected: boolean;
  isSynthetic?: boolean;
}

export default function VideoPlayer({
  frameUrl,
  status,
  isConnected
}: VideoPlayerProps) {
  const isFall = status === 'FALL_DETECTED';
  const [currentTime, setCurrentTime] = useState<string>('');

  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      setCurrentTime(now.toLocaleTimeString('vi-VN', { hour12: false }));
    };
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div
      className={`relative w-full aspect-[4/3] max-h-[560px] bg-slate-950 rounded-2xl overflow-hidden border-2 transition-all duration-300 flex flex-col items-center justify-center shadow-2xl ${
        isFall
          ? 'border-rose-500 shadow-[0_0_50px_rgba(244,63,94,0.45)] ring-4 ring-rose-500/20 animate-pulse'
          : 'border-slate-800/90 shadow-slate-950/90'
      }`}
    >
      {/* Top Left Overlay: Camera Name & Status */}
      <div className="absolute top-4 left-4 z-10 flex flex-wrap items-center gap-2">
        <span
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-mono font-semibold backdrop-blur-md border ${
            isConnected
              ? 'bg-slate-900/85 text-emerald-400 border-emerald-500/40 shadow-sm'
              : 'bg-rose-950/85 text-rose-300 border-rose-500/40'
          }`}
        >
          <span
            className={`w-2 h-2 rounded-full ${
              isConnected ? 'bg-emerald-400 animate-ping' : 'bg-rose-500'
            }`}
          />
          {isConnected ? 'CAM-01 • LIVING ROOM (ONLINE)' : 'CAM-01 (DISCONNECTED)'}
        </span>

        {isFall ? (
          <span className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-bold bg-rose-600 text-white border border-rose-400 backdrop-blur-md shadow-lg shadow-rose-950 animate-bounce font-mono">
            <AlertTriangle className="w-3.5 h-3.5" />
            CRITICAL: FALL DETECTED
          </span>
        ) : (
          <span className="hidden sm:flex items-center gap-1 px-2.5 py-1.5 rounded-full text-[11px] font-mono bg-slate-900/80 text-cyan-400 border border-cyan-800/40 backdrop-blur-md">
            <ShieldCheck className="w-3 h-3 text-cyan-400" />
            PROTECTED
          </span>
        )}
      </div>

      {/* Top Right Overlay: Live Clock & REC Indicator */}
      <div className="absolute top-4 right-4 z-10 flex items-center gap-2 font-mono text-xs">
        <span className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-900/80 backdrop-blur-md border border-slate-800 text-slate-300">
          <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
          REC
        </span>
        <span className="px-2.5 py-1 rounded-full bg-slate-900/80 backdrop-blur-md border border-slate-800 text-slate-200">
          {currentTime || '00:00:00'}
        </span>
      </div>

      {/* Bottom Overlay: AI Engine Pipeline Info */}
      <div className="absolute bottom-3 left-3 right-3 z-10 flex justify-between items-center text-[10px] font-mono text-slate-400 bg-slate-950/75 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-800/60 pointer-events-none">
        <span className="truncate">
          AI: YOLOv8n-Pose (17 Keypoints) + Student AutoEncoder INT8 (ONNX)
        </span>
        <span className="hidden sm:inline-block text-cyan-400/90">
          640x480 @ 30 FPS • WebSocket Stream
        </span>
      </div>

      {/* Main Video Image Frame */}
      {frameUrl && isConnected ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={frameUrl}
          alt="Edge AI Surveillance Live Stream"
          className="w-full h-full object-contain select-none pointer-events-none"
        />
      ) : (
        <div className="flex flex-col items-center justify-center gap-3 text-slate-500 py-16">
          <div className="p-4 rounded-full bg-slate-900 border border-slate-800 shadow-inner">
            <Video className="w-10 h-10 text-slate-600 animate-pulse" />
          </div>
          <p className="text-sm font-medium text-slate-400">
            {isConnected
              ? 'Đang tiếp nhận luồng video camera...'
              : 'Đang kết nối tới Edge Device WebSocket (/ws/video)...'}
          </p>
        </div>
      )}
    </div>
  );
}
