'use client';

import React from 'react';
import { TrendingUp } from 'lucide-react';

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
  const isFall = status === 'FALL_DETECTED';

  // Tính scale đồ thị SVG
  const width = 500;
  const height = 140;
  const padding = 20;

  const maxVal = Math.max(threshold * 2.5, ...scoreHistory, 0.05);

  const getX = (index: number) => {
    if (scoreHistory.length <= 1) return padding;
    return padding + (index / (scoreHistory.length - 1)) * (width - 2 * padding);
  };

  const getY = (val: number) => {
    const clamped = Math.max(0, Math.min(val, maxVal));
    return height - padding - (clamped / maxVal) * (height - 2 * padding);
  };

  const points = scoreHistory.map((val, idx) => `${getX(idx)},${getY(val)}`).join(' ');
  const thresholdY = getY(threshold);

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col gap-3 shadow-lg">
      <div className="flex justify-between items-center border-b border-slate-800/80 pb-2.5">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
          <TrendingUp className="w-4 h-4 text-cyan-400" />
          <span>Real-Time Anomaly Score Tracker</span>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <span className="flex items-center gap-1.5 text-slate-400 font-mono">
            <span className="w-2.5 h-0.5 bg-rose-500 inline-block border-t border-dashed"></span>
            Threshold: {threshold.toFixed(4)}
          </span>
          <span
            className={`font-mono font-bold px-2 py-0.5 rounded text-xs ${
              isFall ? 'bg-rose-500/20 text-rose-400 border border-rose-500/30' : 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
            }`}
          >
            Score: {currentScore.toFixed(4)}
          </span>
        </div>
      </div>

      <div className="w-full overflow-hidden flex items-center justify-center">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-32 overflow-visible">
          <defs>
            <linearGradient id="scoreGradient" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor={isFall ? '#f43f5e' : '#06b6d4'} stopOpacity="0.4" />
              <stop offset="100%" stopColor={isFall ? '#f43f5e' : '#06b6d4'} stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Grid lines */}
          <line x1={padding} y1={padding} x2={width - padding} y2={padding} stroke="#334155" strokeWidth="0.5" strokeDasharray="3 3" />
          <line x1={padding} y1={height / 2} x2={width - padding} y2={height / 2} stroke="#334155" strokeWidth="0.5" strokeDasharray="3 3" />
          <line x1={padding} y1={height - padding} x2={width - padding} y2={height - padding} stroke="#334155" strokeWidth="0.5" />

          {/* Đường ngưỡng cảnh báo (Threshold Line màu đỏ đứt nét) */}
          <line
            x1={padding}
            y1={thresholdY}
            x2={width - padding}
            y2={thresholdY}
            stroke="#f43f5e"
            strokeWidth="1.5"
            strokeDasharray="4 4"
          />

          {/* Vùng fill dưới đồ thị */}
          {scoreHistory.length > 1 && (
            <polygon
              points={`${padding},${height - padding} ${points} ${getX(scoreHistory.length - 1)},${height - padding}`}
              fill="url(#scoreGradient)"
            />
          )}

          {/* Đường vẽ điểm MSE Score */}
          {scoreHistory.length > 1 && (
            <polyline
              fill="none"
              stroke={isFall ? '#f43f5e' : '#22d3ee'}
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={points}
            />
          )}

          {/* Chấm tròn tại điểm mới nhất */}
          {scoreHistory.length > 0 && (
            <circle
              cx={getX(scoreHistory.length - 1)}
              cy={getY(currentScore)}
              r="4.5"
              fill={isFall ? '#f43f5e' : '#22d3ee'}
              className="animate-ping"
            />
          )}
        </svg>
      </div>
    </div>
  );
}
