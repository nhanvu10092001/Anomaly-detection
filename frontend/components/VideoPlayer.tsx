'use client';

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Video, AlertTriangle, ShieldCheck, Camera, SwitchCamera } from 'lucide-react';

interface VideoPlayerProps {
  frameUrl: string | null;
  status: 'NORMAL' | 'FALL_DETECTED';
  isConnected: boolean;
  isSynthetic?: boolean;
  backendUrl?: string;
}

export default function VideoPlayer({
  frameUrl,
  status,
  isConnected,
  backendUrl = 'http://localhost:8000'
}: VideoPlayerProps) {
  const isFall = status === 'FALL_DETECTED';
  const [currentTime, setCurrentTime] = useState<string>('');
  const [isWebcamMode, setIsWebcamMode] = useState<boolean>(false);
  const [webcamFrameUrl, setWebcamFrameUrl] = useState<string | null>(null);
  const [webcamError, setWebcamError] = useState<string | null>(null);

  const hiddenVideoRef = useRef<HTMLVideoElement | null>(null);
  const hiddenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const webcamWsRef = useRef<WebSocket | null>(null);
  const webcamStreamRef = useRef<MediaStream | null>(null);
  const webcamIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const prevWebcamUrlRef = useRef<string | null>(null);

  // Cập nhật đồng hồ thời gian thực
  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      setCurrentTime(now.toLocaleTimeString('vi-VN', { hour12: false }));
    };
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  // Xử lý bật/tắt Webcam Laptop trực tiếp
  const stopWebcam = useCallback(() => {
    if (webcamIntervalRef.current) {
      clearInterval(webcamIntervalRef.current);
      webcamIntervalRef.current = null;
    }
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((track) => track.stop());
      webcamStreamRef.current = null;
    }
    if (webcamWsRef.current) {
      webcamWsRef.current.close();
      webcamWsRef.current = null;
    }
    if (prevWebcamUrlRef.current) {
      URL.revokeObjectURL(prevWebcamUrlRef.current);
      prevWebcamUrlRef.current = null;
    }
    setWebcamFrameUrl(null);
    setIsWebcamMode(false);
  }, []);

  const startWebcam = useCallback(async () => {
    try {
      setWebcamError(null);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 25 } }
      });
      webcamStreamRef.current = stream;

      if (hiddenVideoRef.current) {
        hiddenVideoRef.current.srcObject = stream;
        await hiddenVideoRef.current.play();
      }

      // Kết nối WebSocket Webcam sang Backend
      const wsHost = typeof window !== 'undefined' ? window.location.hostname : 'localhost';
      const wsUrl = `ws://${wsHost}:8000/ws/webcam-feed`;
      const ws = new WebSocket(wsUrl);
      ws.binaryType = 'blob';
      webcamWsRef.current = ws;

      ws.onmessage = (e) => {
        if (e.data instanceof Blob) {
          const newUrl = URL.createObjectURL(e.data);
          const oldUrl = prevWebcamUrlRef.current;
          prevWebcamUrlRef.current = newUrl;
          setWebcamFrameUrl(newUrl);
          if (oldUrl) {
            setTimeout(() => URL.revokeObjectURL(oldUrl), 800);
          }
        }
      };

      // Gửi frame định kỳ từ video sang canvas -> JPEG blob
      const interval = setInterval(() => {
        if (
          hiddenVideoRef.current &&
          hiddenCanvasRef.current &&
          ws.readyState === WebSocket.OPEN
        ) {
          const video = hiddenVideoRef.current;
          const canvas = hiddenCanvasRef.current;
          if (video.videoWidth > 0 && video.videoHeight > 0) {
            canvas.width = 640;
            canvas.height = 480;
            const ctx = canvas.getContext('2d');
            if (ctx) {
              ctx.drawImage(video, 0, 0, 640, 480);
              canvas.toBlob(
                (blob) => {
                  if (blob && ws.readyState === WebSocket.OPEN) {
                    ws.send(blob);
                  }
                },
                'image/jpeg',
                0.75
              );
            }
          }
        }
      }, 100); // ~10 FPS

      webcamIntervalRef.current = interval;
      setIsWebcamMode(true);
    } catch (err: any) {
      console.error('Không thể truy cập Webcam:', err);
      setWebcamError(err.message || 'Không thể mở webcam laptop');
      stopWebcam();
    }
  }, [stopWebcam]);

  useEffect(() => {
    return () => {
      stopWebcam();
    };
  }, [stopWebcam]);

  const activeDisplayUrl = isWebcamMode
    ? webcamFrameUrl
    : (frameUrl || `${backendUrl}/api/video-feed`);

  return (
    <div
      className={`relative w-full aspect-[4/3] max-h-[560px] bg-slate-950 rounded-2xl overflow-hidden border-2 transition-all duration-300 flex flex-col items-center justify-center shadow-2xl ${
        isFall
          ? 'border-rose-500 shadow-[0_0_50px_rgba(244,63,94,0.45)] ring-4 ring-rose-500/20 animate-pulse'
          : 'border-slate-800/90 shadow-slate-950/90'
      }`}
    >
      {/* Hidden elements for browser webcam capture */}
      <video ref={hiddenVideoRef} playsInline muted className="hidden" />
      <canvas ref={hiddenCanvasRef} className="hidden" />

      {/* Top Left Overlay: Camera Name & Status */}
      <div className="absolute top-4 left-4 z-10 flex flex-wrap items-center gap-2">
        <span
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-mono font-semibold backdrop-blur-md border ${
            isConnected || isWebcamMode
              ? 'bg-slate-900/85 text-emerald-400 border-emerald-500/40 shadow-sm'
              : 'bg-rose-950/85 text-rose-300 border-rose-500/40'
          }`}
        >
          <span
            className={`w-2 h-2 rounded-full ${
              isConnected || isWebcamMode ? 'bg-emerald-400 animate-ping' : 'bg-rose-500'
            }`}
          />
          {isWebcamMode
            ? 'CAM-01 • LOCAL WEBCAM (ONLINE)'
            : (isConnected ? 'CAM-01 • LIVING ROOM (CCTV ONLINE)' : 'CAM-01 (CONNECTING...)')}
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

      {/* Top Right Overlay: Live Clock & Switch Camera Controls */}
      <div className="absolute top-4 right-4 z-10 flex items-center gap-2 font-mono text-xs">
        <button
          onClick={isWebcamMode ? stopWebcam : startWebcam}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full backdrop-blur-md border text-xs font-semibold transition-all shadow-md cursor-pointer ${
            isWebcamMode
              ? 'bg-cyan-600 text-white border-cyan-400 hover:bg-cyan-500'
              : 'bg-slate-900/85 text-slate-200 border-slate-700 hover:bg-slate-800 hover:text-cyan-300'
          }`}
          title={isWebcamMode ? 'Chuyển về Camera Giám Sát CCTV' : 'Dùng Webcam Laptop Trực Tiếp'}
        >
          {isWebcamMode ? (
            <>
              <SwitchCamera className="w-3.5 h-3.5" />
              <span>Về Camera CCTV</span>
            </>
          ) : (
            <>
              <Camera className="w-3.5 h-3.5 text-cyan-400" />
              <span>Dùng Webcam Laptop</span>
            </>
          )}
        </button>

        <span className="hidden sm:flex items-center gap-1.5 px-2.5 py-1.5 rounded-full bg-slate-900/80 backdrop-blur-md border border-slate-800 text-slate-300">
          <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
          REC
        </span>
        <span className="px-2.5 py-1.5 rounded-full bg-slate-900/80 backdrop-blur-md border border-slate-800 text-slate-200">
          {currentTime || '00:00:00'}
        </span>
      </div>

      {/* Bottom Overlay: AI Engine Pipeline Info */}
      <div className="absolute bottom-3 left-3 right-3 z-10 flex justify-between items-center text-[10px] font-mono text-slate-400 bg-slate-950/75 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-800/60 pointer-events-none">
        <span className="truncate">
          AI Engine: YOLOv8n-Pose (17 Keypoints) + Student AutoEncoder INT8 (ONNX)
        </span>
        <span className="hidden sm:inline-block text-cyan-400/90">
          640x480 @ 10 FPS • {isWebcamMode ? 'Browser Webcam Feed' : 'Edge Device CCTV Feed'}
        </span>
      </div>

      {/* Main Video Image Frame */}
      {activeDisplayUrl ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={activeDisplayUrl}
          alt="AIoT Surveillance Live Camera Feed"
          className="w-full h-full object-contain select-none pointer-events-none"
        />
      ) : (
        <div className="flex flex-col items-center justify-center gap-3 text-slate-500 py-16">
          <div className="p-4 rounded-full bg-slate-900 border border-slate-800 shadow-inner">
            <Video className="w-10 h-10 text-slate-600 animate-pulse" />
          </div>
          <p className="text-sm font-medium text-slate-400">
            {isConnected
              ? 'Đang tiếp nhận luồng video camera giám sát...'
              : 'Đang kết nối tới Edge Device Gateway (/ws/video)...'}
          </p>
          {webcamError && (
            <p className="text-xs text-rose-400">{webcamError}</p>
          )}
        </div>
      )}
    </div>
  );
}
