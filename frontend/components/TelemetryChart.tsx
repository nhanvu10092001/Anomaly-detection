'use client';

import React from 'react';

interface TelemetryChartProps {
  scoreHistory: number[];
  threshold: number;
  currentScore: number;
  status: string;
  t?: (key: string) => string;
}

export default function TelemetryChart({
  scoreHistory = [],
  threshold = 0.58,
  currentScore = 0.0,
  status,
  t = (s) => s,
}: TelemetryChartProps) {
  const safeThreshold = Number.isFinite(threshold) ? threshold : 0.58;
  const isFall = status === 'FALL_DETECTED';
  const strokeColor = isFall ? '#ef4444' : '#10b981';

  // Khung hình viewBox tỉ lệ chuẩn
  const width = 600;
  const height = 110;

  // Căn chỉnh lề đủ khoảng trống cho số Y và X
  const padLeft = 45;
  const padRight = 15;
  const padTop = 12;
  const padBottom = 22;

  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const maxVal = Math.max(1.0, safeThreshold * 1.25, ...scoreHistory);

  const getX = (index: number) => {
    if (scoreHistory.length <= 1) return padLeft;
    return padLeft + (index / (scoreHistory.length - 1)) * plotW;
  };

  const getY = (val: number) => {
    const clamped = Math.max(0, Math.min(maxVal, val));
    return padTop + plotH - (clamped / maxVal) * plotH;
  };

  const thresholdY = getY(safeThreshold);

  const points = scoreHistory
    .map((val, idx) => `${getX(idx).toFixed(1)},${getY(val).toFixed(1)}`)
    .join(' ');

  const lastX = scoreHistory.length > 0 ? getX(scoreHistory.length - 1) : padLeft;

  return (
    <div className="bg-zinc-900 border border-zinc-800 rounded-lg p-3 flex flex-col gap-2">
      {/* Header chỉ số */}
      <div className="flex flex-wrap justify-between items-center gap-2 border-b border-zinc-800 pb-2">
        <div>
          <h3 className="text-sm font-semibold text-zinc-100">
            {t('Biểu đồ điểm bất thường')}
          </h3>
          <p className="text-xs text-zinc-500">
            {t('Cửa sổ 50 mẫu gần nhất (~5 giây @ 10Hz)')}
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono tabular-nums">
          <span className="flex items-center gap-1.5 text-zinc-400">
            <span className="w-3 border-t-2 border-dashed border-amber-500 inline-block" />
            {t('Ngưỡng:')} <strong className="text-zinc-200 text-sm">{safeThreshold.toFixed(4)}</strong>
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

      {/* Vùng vẽ Chart SVG */}
      <div className="w-full">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-24 select-none block overflow-visible"
        >
          <defs>
            <linearGradient id="scoreAreaGrad" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor={strokeColor} stopOpacity="0.25" />
              <stop offset="100%" stopColor={strokeColor} stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Đường lưới ngang & Số trục Y */}
          <line
            x1={padLeft}
            y1={padTop}
            x2={width - padRight}
            y2={padTop}
            className="stroke-zinc-800"
            strokeWidth="1"
          />
          <text
            x={padLeft - 8}
            y={padTop + 4}
            textAnchor="end"
            className="fill-zinc-400 text-[11px] font-mono font-semibold"
          >
            {maxVal.toFixed(2)}
          </text>

          <line
            x1={padLeft}
            y1={padTop + plotH / 2}
            x2={width - padRight}
            y2={padTop + plotH / 2}
            className="stroke-zinc-800/60"
            strokeWidth="1"
            strokeDasharray="3 3"
          />

          <line
            x1={padLeft}
            y1={padTop + plotH}
            x2={width - padRight}
            y2={padTop + plotH}
            className="stroke-zinc-800"
            strokeWidth="1"
          />
          <text
            x={padLeft - 8}
            y={padTop + plotH + 4}
            textAnchor="end"
            className="fill-zinc-400 text-[11px] font-mono font-semibold"
          >
            0.00
          </text>

          {/* Đường ngưỡng Cảnh báo */}
          <line
            x1={padLeft}
            y1={thresholdY}
            x2={width - padRight}
            y2={thresholdY}
            stroke="#f59e0b"
            strokeWidth="1.8"
            strokeDasharray="4 3"
          />
          <text
            x={padLeft - 8}
            y={thresholdY + 4}
            textAnchor="end"
            className="fill-amber-400 text-[11px] font-mono font-bold"
          >
            {safeThreshold.toFixed(2)}
          </text>

          {/* Vùng tô Gradient */}
          {scoreHistory.length > 1 && (
            <polygon
              points={`${padLeft},${padTop + plotH} ${points} ${lastX},${padTop + plotH}`}
              fill="url(#scoreAreaGrad)"
            />
          )}

          {/* Đường vẽ nét đậm 2.5px */}
          {scoreHistory.length > 1 && (
            <polyline
              fill="none"
              stroke={strokeColor}
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={points}
            />
          )}

          {/* Chấm tròn neo điểm mới nhất */}
          {scoreHistory.length > 0 && (
            <circle
              cx={lastX}
              cy={getY(currentScore)}
              r="4.5"
              fill={strokeColor}
              className="stroke-zinc-950"
              strokeWidth="2"
            />
          )}

          {/* Nhãn nhãn thời gian X-Axis (Đặt y={padTop + plotH - 6} để chắc chắn nằm an toàn phía trên đáy chart) */}
          <text
            x={padLeft + 6}
            y={padTop + plotH - 6}
            className="fill-zinc-400 text-[11px] font-mono font-semibold"
          >
            -5.0s
          </text>
          <text
            x={width - padRight - 6}
            y={padTop + plotH - 6}
            textAnchor="end"
            className="fill-zinc-400 text-[11px] font-mono font-semibold"
          >
            {t('Hiện tại')}
          </text>
        </svg>
      </div>
    </div>
  );
}