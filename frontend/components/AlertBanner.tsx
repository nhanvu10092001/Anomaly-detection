'use client';

import React, { useEffect, useRef } from 'react';
import { AlertOctagon, BellRing, PhoneCall } from 'lucide-react';

interface AlertBannerProps {
  status: 'NORMAL' | 'FALL_DETECTED';
  anomalyScore: number;
  threshold: number;
}

export default function AlertBanner({ status, anomalyScore, threshold }: AlertBannerProps) {
  const isFall = status === 'FALL_DETECTED';
  const audioCtxRef = useRef<AudioContext | null>(null);

  // Kích hoạt còi báo động qua Web Audio API khi có sự cố ngã
  useEffect(() => {
    if (!isFall) return;

    try {
      if (!audioCtxRef.current) {
        audioCtxRef.current = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        ctx.resume();
      }

      // Tạo âm thanh bip kép (Dual-tone alarm)
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(880, ctx.currentTime); // 880 Hz
      osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.2);

      gain.gain.setValueAtTime(0.15, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.25);

      osc.connect(gain);
      gain.connect(ctx.destination);

      osc.start();
      osc.stop(ctx.currentTime + 0.25);
    } catch {
      // Bỏ qua nếu trình duyệt chặn audio autoplay
    }
  }, [isFall]);

  if (!isFall) return null;

  return (
    <div className="w-full bg-gradient-to-r from-rose-950 via-rose-900 to-rose-950 border-2 border-rose-500 rounded-2xl p-4 flex flex-col sm:flex-row items-center justify-between gap-4 shadow-[0_0_50px_rgba(244,63,94,0.4)] animate-pulse">
      <div className="flex items-center gap-3.5">
        <div className="p-3 bg-rose-600 rounded-xl text-white shadow-lg shadow-rose-900/50">
          <AlertOctagon className="w-8 h-8 animate-spin" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-lg font-black tracking-wide text-white">
              CẢNH BÁO KHẨN CẤP: PHÁT HIỆN TÉ NGÃ!
            </h2>
            <span className="flex items-center gap-1 text-[11px] font-bold bg-white text-rose-900 px-2 py-0.5 rounded-full">
              <BellRing className="w-3 h-3 animate-bounce" /> ALARM ACTIVE
            </span>
          </div>
          <p className="text-xs text-rose-200 mt-0.5">
            Anomaly MSE: <span className="font-mono font-bold text-white">{anomalyScore.toFixed(4)}</span> (vượt ngưỡng {threshold.toFixed(4)})
          </p>
        </div>
      </div>

      <div className="flex items-center gap-3">
        <button
          onClick={() => alert("Đã gửi tín hiệu cứu hộ khẩn cấp tới người thân và trung tâm y tế!")}
          className="px-4 py-2 bg-white hover:bg-rose-50 text-rose-900 font-bold rounded-xl text-xs flex items-center gap-2 shadow-lg transition-all"
        >
          <PhoneCall className="w-4 h-4" />
          Liên hệ cứu hộ khẩn cấp
        </button>
      </div>
    </div>
  );
}
