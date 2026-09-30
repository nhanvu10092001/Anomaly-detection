'use client';

import React from 'react';
import { Cpu, Zap, HardDrive, Layers } from 'lucide-react';
import { TelemetryData } from '@/hooks/useWebSocketStream';

interface MetricsHUDProps {
  telemetry: TelemetryData | null;
}

export default function MetricsHUD({ telemetry }: MetricsHUDProps) {
  const fps = telemetry?.fps ?? 0;
  const totalLat = telemetry?.latency_total_ms ?? 0;
  const stage1Lat = telemetry?.latency_stage1_ms ?? 0;
  const stage2Lat = telemetry?.latency_stage2_ms ?? 0;
  const modelSize = telemetry?.model_size ?? '--';
  const modelName = telemetry?.active_model_name ?? 'Loading...';

  const fpsColor =
    fps >= 25 ? 'text-emerald-400' : fps >= 15 ? 'text-amber-400' : 'text-rose-400';

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col gap-4 shadow-lg">
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-2.5">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
          <Cpu className="w-4 h-4 text-emerald-400" />
          <span>Edge Hardware Metrics</span>
        </div>
        <span className="text-xs bg-slate-950 border border-slate-800 px-2.5 py-0.5 rounded text-slate-400 font-mono">
          Device: Edge CPU
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3">
        {/* Card FPS */}
        <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col justify-between">
          <span className="text-xs text-slate-400 flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5 text-amber-400" />
            Inference FPS
          </span>
          <div className="flex items-baseline gap-1 mt-1">
            <span className={`text-2xl font-bold font-mono ${fpsColor}`}>{fps.toFixed(1)}</span>
            <span className="text-xs text-slate-500">frames/s</span>
          </div>
        </div>

        {/* Card Total Latency */}
        <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col justify-between">
          <span className="text-xs text-slate-400 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            Total Latency
          </span>
          <div className="flex items-baseline gap-1 mt-1">
            <span className="text-2xl font-bold font-mono text-slate-100">{totalLat.toFixed(1)}</span>
            <span className="text-xs text-slate-500">ms</span>
          </div>
        </div>

        {/* Card Stage 1 Latency */}
        <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col justify-between">
          <span className="text-xs text-slate-400 flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 text-indigo-400" />
            Stage 1: YOLO Pose
          </span>
          <div className="flex items-baseline gap-1 mt-1">
            <span className="text-lg font-bold font-mono text-indigo-300">{stage1Lat.toFixed(1)}</span>
            <span className="text-xs text-slate-500">ms</span>
          </div>
        </div>

        {/* Card Stage 2 Latency */}
        <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col justify-between">
          <span className="text-xs text-slate-400 flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 text-teal-400" />
            Stage 2: AutoEncoder
          </span>
          <div className="flex items-baseline gap-1 mt-1">
            <span className="text-lg font-bold font-mono text-teal-300">{stage2Lat.toFixed(2)}</span>
            <span className="text-xs text-slate-500">ms</span>
          </div>
        </div>
      </div>

      {/* Model Size on Edge */}
      <div className="bg-slate-950/90 border border-slate-800/80 rounded-xl p-3 flex justify-between items-center text-xs">
        <div className="flex items-center gap-2">
          <HardDrive className="w-4 h-4 text-purple-400" />
          <div className="flex flex-col">
            <span className="text-slate-400 font-medium">Stage 2 Active Model:</span>
            <span className="text-slate-200 font-semibold truncate max-w-[160px]">{modelName}</span>
          </div>
        </div>
        <span className="px-2.5 py-1 bg-purple-500/10 border border-purple-500/20 text-purple-300 font-mono font-bold rounded-lg">
          {modelSize}
        </span>
      </div>
    </div>
  );
}
