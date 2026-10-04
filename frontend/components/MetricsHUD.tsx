'use client';

import React from 'react';
import { Cpu, Zap, HardDrive, Layers, Volume2, Database, Server } from 'lucide-react';
import { TelemetryData } from '@/hooks/useWebSocketStream';

interface MetricsHUDProps {
  telemetry: TelemetryData | null;
}

export default function MetricsHUD({ telemetry }: MetricsHUDProps) {
  const fps = telemetry?.fps ?? 0;
  const totalLat = telemetry?.latency_total_ms ?? 0;
  const stage1Lat = telemetry?.latency_stage1_ms ?? 0;
  const stage2Lat = telemetry?.latency_stage2_ms ?? 0;
  const modelSize = telemetry?.model_size ?? '43 KB';
  const modelName = telemetry?.active_model_name ?? 'Quantized INT8 (ONNX Runtime)';
  const deviceId = telemetry?.device_id ?? 'edge-device-01';

  const fpsColor =
    fps >= 8 ? 'text-emerald-400' : fps >= 5 ? 'text-amber-400' : 'text-rose-400';

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col gap-4 shadow-lg">
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-2.5">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
          <Cpu className="w-4 h-4 text-emerald-400" />
          <span>Thông Số Kỹ Thuật Thiết Bị Biên (Edge)</span>
        </div>
        <span className="text-xs bg-slate-950 border border-slate-800 px-2.5 py-0.5 rounded text-cyan-400 font-mono font-medium">
          {deviceId}
        </span>
      </div>

      {/* Grid thống kê FPS & Độ trễ */}
      <div className="grid grid-cols-2 gap-3">
        {/* Card FPS */}
        <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col justify-between">
          <span className="text-xs text-slate-400 flex items-center justify-between">
            <span className="flex items-center gap-1.5">
              <Zap className="w-3.5 h-3.5 text-amber-400" />
              Tốc độ xử lý
            </span>
            <span className="text-[10px] text-slate-500 font-mono">Chuẩn 10 FPS</span>
          </span>
          <div className="flex items-baseline gap-1 mt-1">
            <span className={`text-2xl font-bold font-mono ${fpsColor}`}>{fps.toFixed(1)}</span>
            <span className="text-xs text-slate-500">FPS</span>
          </div>
        </div>

        {/* Card Total Latency */}
        <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col justify-between">
          <span className="text-xs text-slate-400 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            Tổng Độ Trễ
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
            Stage 2: INT8 Model
          </span>
          <div className="flex items-baseline gap-1 mt-1">
            <span className="text-lg font-bold font-mono text-teal-300">{stage2Lat.toFixed(2)}</span>
            <span className="text-xs text-slate-500">ms</span>
          </div>
        </div>
      </div>

      {/* Thông tin 2 mô hình đã tối ưu INT8 */}
      <div className="bg-slate-950/90 border border-slate-800/80 rounded-xl p-3 flex flex-col gap-2 text-xs">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-purple-400" />
            <span className="text-slate-300 font-semibold">Dual Models INT8 (Đã lượng tử hóa):</span>
          </div>
          <span className="px-2 py-0.5 bg-purple-500/10 border border-purple-500/20 text-purple-300 font-mono font-bold rounded">
            ~4.2 MB Tổng
          </span>
        </div>
        <div className="flex flex-col gap-1 text-[11px] text-slate-400 font-mono pl-6">
          <div className="flex items-center justify-between">
            <span className="text-slate-300">• Stage 1 Pose:</span>
            <span className="text-indigo-400">YOLOv8n-Pose INT8 ONNX (4.16 MB)</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-300">• Stage 2 Anomaly:</span>
            <span className="text-teal-400">Student AutoEncoder INT8 (43 KB)</span>
          </div>
        </div>
      </div>

      {/* Trạng thái kết nối phần cứng & dịch vụ */}
      <div className="flex flex-col gap-1.5 pt-1 text-[11px] text-slate-400">
        <div className="flex items-center justify-between py-1 border-b border-slate-800/50">
          <span className="flex items-center gap-1.5 text-slate-400">
            <Volume2 className="w-3.5 h-3.5 text-amber-400" />
            Còi Báo Động Tại Biên:
          </span>
          <span className="text-emerald-400 font-medium">Sẵn sàng (960Hz - 1440Hz)</span>
        </div>
        <div className="flex items-center justify-between py-1 border-b border-slate-800/50">
          <span className="flex items-center gap-1.5 text-slate-400">
            <Server className="w-3.5 h-3.5 text-indigo-400" />
            Message Queue:
          </span>
          <span className="text-slate-300 font-mono">Kafka (aiot.alerts)</span>
        </div>
        <div className="flex items-center justify-between py-1">
          <span className="flex items-center gap-1.5 text-slate-400">
            <Database className="w-3.5 h-3.5 text-cyan-400" />
            Lưu Trữ Ảnh Snapshot:
          </span>
          <span className="text-slate-300 font-mono">MinIO S3 Bucket</span>
        </div>
      </div>
    </div>
  );
}
