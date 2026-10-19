'use client';

import React, { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Volume2, VolumeX, Check } from 'lucide-react';
import { useI18n } from '@/lib/preferences';

interface AlertBannerProps {
  status: 'NORMAL' | 'FALL_DETECTED';
  anomalyScore: number;
  threshold: number;
  onAcknowledgeLatest?: () => void;
}

export default function AlertBanner({
  status,
  anomalyScore,
  threshold,
  onAcknowledgeLatest
}: AlertBannerProps) {
  const { t } = useI18n();
  const isFall = status === 'FALL_DETECTED';
  const audioCtxRef = useRef<AudioContext | null>(null);
  const [isMuted, setIsMuted] = useState<boolean>(false);
  const [notified, setNotified] = useState<boolean>(false);

  useEffect(() => {
    if (!isFall || isMuted) return;

    try {
      if (!audioCtxRef.current) {
        audioCtxRef.current = new (window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        ctx.resume();
      }

      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(880, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.2);

      gain.gain.setValueAtTime(0.12, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.25);

      osc.connect(gain);
      gain.connect(ctx.destination);

      osc.start();
      osc.stop(ctx.currentTime + 0.25);
    } catch {
      // Bỏ qua nếu trình duyệt chặn tự động phát âm thanh
    }
  }, [isFall, isMuted]);

  if (!isFall) return null;

  return (
    <div
      role="alert"
      className="w-full bg-red-950/90 border border-red-700 border-l-4 border-l-red-500 rounded-lg px-4 py-3 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3"
    >
      <div className="flex items-start sm:items-center gap-3">
        <div className="p-2 bg-red-900/80 border border-red-700 rounded-md text-red-200 shrink-0">
          <AlertTriangle className="w-5 h-5" />
        </div>
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-bold text-zinc-50 tracking-tight">
              {t('CẢNH BÁO SỰ CỐ: PHÁT HIỆN NGƯỜI TÉ NGÃ TRONG VÙNG GIÁM SÁT')}
            </h2>
          </div>
          <p className="text-xs text-red-200 mt-0.5 font-mono tabular-nums">
            {t('Điểm bất thường:')} <strong className="text-zinc-50">{anomalyScore.toFixed(4)}</strong> ({t('Ngưỡng kích hoạt:')} {threshold.toFixed(4)})
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2 self-end sm:self-center">
        <button
          type="button"
          onClick={() => setIsMuted((m) => !m)}
          className="px-2.5 py-1.5 rounded-md bg-red-900/60 hover:bg-red-900 border border-red-700/80 text-red-100 text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer"
        >
          {isMuted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
          <span>{isMuted ? t('Đã tắt còi') : t('Tắt tiếng còi')}</span>
        </button>

        <button
          type="button"
          onClick={() => {
            setNotified(true);
            onAcknowledgeLatest?.();
            setTimeout(() => setNotified(false), 4000);
          }}
          className={`px-3 py-1.5 rounded-md text-xs font-semibold inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
            notified
              ? 'bg-emerald-600 text-white border border-emerald-500'
              : 'bg-zinc-50 hover:bg-zinc-200 text-zinc-950'
          }`}
        >
          {notified ? (
            <>
              <Check className="w-3.5 h-3.5" />
              <span>{t('Đã ghi nhận xử lý')}</span>
            </>
          ) : (
            <span>{t('Xác nhận & Báo trực ca')}</span>
          )}
        </button>
      </div>
    </div>
  );
}

