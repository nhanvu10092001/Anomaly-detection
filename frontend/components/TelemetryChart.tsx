'use client';

import React from 'react';
import { useI18n } from '@/lib/preferences';

interface TelemetryChartProps {
  scoreHistory: number[];
  threshold: number;
  currentScore: number;
  status: 'NORMAL' | 'FALL_DETECTED';
}

export default function TelemetryChart({
  scoreHistory,
  threshold,
  currentScore,
  status
}: TelemetryChartProps) {
  const { t } = useI18n();
  const isFall = status === 'FALL_DETECTED';

  const width = 560;
  const height = 136;
  const padLeft = 44;
  const padRight = 14;
  const padTop = 10;
  const padBottom = 10;

  const safeThreshold = threshold > 0 ? threshold : 0.5;
  const maxVal = Math.max(safeThreshold * 1.8, ...scoreHistory, 0.1);
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const getX = (index: number) => {
    if (scoreHistory.length <= 1) return padLeft;
    return padLeft + (index / (scoreHistory.length - 1)) * plotW;
  };

  const getY = (val: number) => {
    const clamped = Math.max(0, Math.min(val, maxVal));
    return padTop + plotH - (clamped / maxVal) * plotH;
  };

  const points = scoreHistory.map((val, idx) => `${getX(idx)},${getY(val)}`).join(' ');
  const thresholdY = getY(safeThreshold);
  const strokeColor = isFall ? '#ef4444' : '#10b981';

  return (
    <div className="bg-zinc-900 border border-zinc-800 rounded-lg p-2.5 flex flex-col gap-2.5">
      <div className="flex flex-wrap justify-between items-center gap-2 border-b border-zinc-800 pb-2.5">
        <div>
          <h3 className="text-sm font-semibold text-zinc-100">
            {t('Biểu đồ điểm bất thường')}
          </h3>
          <p className="text-xs text-zinc-500">
            {t('Cửa sổ 50 mẫu gần nhất (~5 giây @ 10Hz)')}
          </p>
        </div>

        <div className="flex items-center gap-4 text-xs font-mono tabular-nums">
          <span className="flex items-center gap-1.5 text-zinc-400">
            <span className="w-3 border-t border-dashed border-amber-500 inline-block" />
            {t('Ngưỡng:')} <strong className="text-zinc-200">{safeThreshold.toFixed(4)}</strong>
          </span>
          <span
            className={`px-2 py-0.5 rounded font-semibold border ${
              isFall
                ? 'bg-red-950/80 text-red-400 border-red-800'
                : 'bg-zinc-800 text-emerald-400 border-zinc-700'
            }`}
          >
            {t('Hiện tại:')} {currentScore.toFixed(4)}
          </span>
        </div>
      </div>

      <div className="w-full overflow-hidden">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-32 select-none">
          <defs>
            <linearGradient id="scoreAreaGrad" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor={strokeColor} stopOpacity="0.18" />
              <stop offset="100%" stopColor={strokeColor} stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Đường lưới ngang & Nhãn trục Y */}
          <line x1={padLeft} y1={padTop} x2={width - padRight} y2={padTop} className="stroke-zinc-800" strokeWidth="1" />
          <text x={padLeft - 6} y={padTop + 4} textAnchor="end" className="fill-zinc-500 text-[10px] font-mono">
            {maxVal.toFixed(2)}
          </text>

          <line
            x1={padLeft}
            y1={padTop + plotH / 2}
            x2={width - padRight}
            y2={padTop + plotH / 2}
            className="stroke-zinc-800"
            strokeWidth="1"
            strokeDasharray="2 2"
          />

          <line
            x1={padLeft}
            y1={padTop + plotH}
            x2={width - padRight}
            y2={padTop + plotH}
            className="stroke-zinc-800"
            strokeWidth="1"
          />
          <text x={padLeft - 6} y={padTop + plotH + 3} textAnchor="end" className="fill-zinc-500 text-[10px] font-mono">
            0.00
          </text>

          {/* Đường ngưỡng cảnh báo (Threshold) */}
          <line
            x1={padLeft}
            y1={thresholdY}
            x2={width - padRight}
            y2={thresholdY}
            stroke="#f59e0b"
            strokeWidth="1.2"
            strokeDasharray="4 4"
          />
          <text
            x={padLeft - 6}
            y={Math.max(padTop + 10, Math.min(padTop + plotH - 6, thresholdY + 3))}
            textAnchor="end"
            className="fill-amber-400 text-[10px] font-mono"
          >
            {safeThreshold.toFixed(2)}
          </text>

          {/* Vùng tô dưới đường biểu đồ */}
          {scoreHistory.length > 1 && (
            <polygon
              points={`${padLeft},${padTop + plotH} ${points} ${getX(scoreHistory.length - 1)},${padTop + plotH}`}
              fill="url(#scoreAreaGrad)"
            />
          )}

          {/* Đường nối dữ liệu */}
          {scoreHistory.length > 1 && (
            <polyline
              fill="none"
              stroke={strokeColor}
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={points}
            />
          )}

          {/* Chấm neo cố định tại điểm mới nhất */}
          {scoreHistory.length > 0 && (
            <circle
              cx={getX(scoreHistory.length - 1)}
              cy={getY(currentScore)}
              r="3.5"
              fill={strokeColor}
              className="stroke-zinc-950"
              strokeWidth="1.5"
            />
          )}

          {/* Nhãn trục X */}
          <text x={padLeft} y={height - 4} className="fill-zinc-600 text-[10px] font-mono">
            -5.0s
          </text>
          <text x={width - padRight} y={height - 4} textAnchor="end" className="fill-zinc-500 text-[10px] font-mono">
            {t('Hiện tại')}
          </text>
        </svg>
      </div>
    </div>
  );
}

