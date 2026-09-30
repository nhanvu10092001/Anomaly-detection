'use client';

import React from 'react';
import { Video, AlertTriangle } from 'lucide-react';

interface VideoPlayerProps {
  frameUrl: string | null;
  status: 'NORMAL' | 'FALL_DETECTED';
  isConnected: boolean;
  isSynthetic: boolean;
}

export default function VideoPlayer({
  frameUrl,
  status,
  isConnected,
  isSynthetic
}: VideoPlayerProps) {
  const isFall = status === 'FALL_DETECTED';

  return (
    <div
      className={`relative w-full aspect-[4/3] max-h-[520px] bg-slate-950 rounded-2xl overflow-hidden border-2 transition-all duration-300 flex flex-col items-center justify-center shadow-2xl ${
        isFall
          ? 'border-rose-500 shadow-[0_0_40px_rgba(244,63,94,0.35)] animate-pulse'
          : 'border-slate-800 shadow-slate-950/80'
      }`}
    >
      {/* Badge trạng thái kết nối góc trên trái */}
      <div className="absolute top-4 left-4 z-10 flex items-center gap-2">
        <span
          className={`flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold backdrop-blur-md border ${
            isConnected
              ? 'bg-slate-900/80 text-emerald-400 border-emerald-500/30'
              : 'bg-rose-950/80 text-rose-300 border-rose-500/30'
          }`}
        >
          <span
            className={`w-2 h-2 rounded-full ${
              isConnected ? 'bg-emerald-400 animate-ping' : 'bg-rose-500'
            }`}
          />
          {isConnected ? (isSynthetic ? 'VIRTUAL CAMERA LIVE' : 'LIVE EDGE STREAM') : 'DISCONNECTED'}
        </span>

        {isFall && (
          <span className="flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-rose-600/90 text-white border border-rose-400 backdrop-blur-md animate-bounce">
            <AlertTriangle className="w-3.5 h-3.5" />
            CRITICAL: FALL DETECTED
          </span>
        )}
      </div>

      {/* Frame video chính */}
      {frameUrl && isConnected ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={frameUrl}
          alt="Edge AI Live Stream"
          className="w-full h-full object-contain select-none pointer-events-none"
        />
      ) : (
        <div className="flex flex-col items-center justify-center gap-3 text-slate-500">
          <div className="p-4 rounded-full bg-slate-900 border border-slate-800">
            <Video className="w-10 h-10 text-slate-600 animate-pulse" />
          </div>
          <p className="text-sm font-medium text-slate-400">
            {isConnected ? 'Đang nhận diện khung hình...' : 'Đang kết nối tới Edge Server WebSocket (/ws/video)...'}
          </p>
        </div>
      )}
    </div>
  );
}
