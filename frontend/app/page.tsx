'use client';

import React from 'react';
import { Activity, ShieldCheck, Radio, Server, CheckCircle2, ShieldAlert } from 'lucide-react';
import { useWebSocketStream } from '@/hooks/useWebSocketStream';
import VideoPlayer from '@/components/VideoPlayer';
import TelemetryChart from '@/components/TelemetryChart';
import MetricsHUD from '@/components/MetricsHUD';
import AlertBanner from '@/components/AlertBanner';
import EventLogsTable from '@/components/EventLogsTable';

export default function Home() {
  const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';
  const {
    frameUrl,
    telemetry,
    scoreHistory,
    isConnected,
    alerts,
    acknowledgeAlert
  } = useWebSocketStream(backendUrl);

  const status = telemetry?.status ?? 'NORMAL';
  const anomalyScore = telemetry?.anomaly_score ?? 0;
  const threshold = telemetry?.threshold ?? 0.023158;
  const isSynthetic = telemetry?.is_synthetic ?? false;
  const deviceId = telemetry?.device_id ?? 'edge-device-01';

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-cyan-500 selection:text-slate-950">
      {/* Header bar */}
      <header className="border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md sticky top-0 z-30 px-6 py-4">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3">
          <div className="flex items-center gap-3">
            <div className="p-2.5 bg-cyan-500/10 rounded-xl text-cyan-400 border border-cyan-500/20 shadow-[0_0_15px_rgba(6,182,212,0.15)]">
              <Activity className="w-6 h-6 animate-pulse" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-extrabold tracking-tight text-slate-100">
                  Hệ Thống Giám Sát Té Ngã AIoT (Edge Fall Surveillance)
                </h1>
                <span className="text-[10px] uppercase font-mono font-bold tracking-wider px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-400 border border-emerald-800/60 flex items-center gap-1">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  Mô hình Tối Ưu Đã Kích Hoạt
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Stage 1 YOLOv8n-Pose INT8 (4.16 MB) + Stage 2 Student Autoencoder INT8 (43 KB) trên thiết bị biên ({deviceId})
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800">
              <Radio className={`w-3.5 h-3.5 ${isConnected ? 'text-emerald-400 animate-pulse' : 'text-rose-500'}`} />
              <span className="text-slate-300 font-mono">
                {isConnected ? `Edge Gateway: ${deviceId} (ONLINE)` : 'Edge Gateway: OFFLINE'}
              </span>
            </div>

            <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800 text-slate-300">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span>Chế độ: Production</span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content Dashboard */}
      <main className="max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col gap-5 flex-1">
        {/* Banner cảnh báo khẩn cấp khi phát hiện té ngã */}
        <AlertBanner
          status={status}
          anomalyScore={anomalyScore}
          threshold={threshold}
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Cột trái (Chính): Video Live Stream & Telemetry Chart */}
          <div className="lg:col-span-7 xl:col-span-8 flex flex-col gap-5">
            <VideoPlayer
              frameUrl={frameUrl}
              status={status}
              isConnected={isConnected}
              isSynthetic={isSynthetic}
              backendUrl={backendUrl}
            />

            <TelemetryChart
              scoreHistory={scoreHistory}
              threshold={threshold}
              currentScore={anomalyScore}
              status={status}
            />
          </div>

          {/* Cột phải: Thông số phần cứng & Trạng thái hệ thống */}
          <div className="lg:col-span-5 xl:col-span-4 flex flex-col gap-5">
            <MetricsHUD telemetry={telemetry} />

            {/* Production Architecture Card */}
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col gap-3.5 shadow-lg">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-2.5">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                  <Server className="w-4 h-4 text-cyan-400" />
                  <span>Quy Trình Xử Lý AIoT Biên</span>
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800/60 font-semibold">
                  HOẠT ĐỘNG 24/7
                </span>
              </div>

              <div className="flex flex-col gap-2.5 text-xs">
                <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800/80 flex items-start gap-2.5">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-semibold text-slate-200 block">Tầng 1: Trích Xuất Khung Xương (YOLOv8-Pose)</span>
                    <span className="text-slate-400 text-[11px]">Nhận diện 17 điểm khớp xương người với độ chính xác cao.</span>
                  </div>
                </div>

                <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800/80 flex items-start gap-2.5">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-semibold text-slate-200 block">Tầng 2: Anomaly AutoEncoder INT8 (ONNX)</span>
                    <span className="text-slate-400 text-[11px]">Mô hình lượng hóa INT8 siêu nhẹ 43 KB, độ trễ suy luận chỉ 0.4ms.</span>
                  </div>
                </div>

                <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800/80 flex items-start gap-2.5">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-semibold text-slate-200 block">Cảnh Báo Kép: Âm Thanh Tại Chỗ + Cloud S3</span>
                    <span className="text-slate-400 text-[11px]">Hú còi siren tần số 960Hz-1440Hz tại biên và đẩy ảnh snapshot lên MinIO.</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Bảng Lịch Sử Sự Cố Té Ngã (Kafka Consumer -> PostgreSQL DB + MinIO Snapshots) */}
        <EventLogsTable
          alerts={alerts}
          onAcknowledge={acknowledgeAlert}
        />
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-900 px-6 py-3 text-center text-xs text-slate-500">
        AIoT Production System: Edge AI Fall Detection with Kafka Event Streaming, MinIO Object Storage & PostgreSQL
      </footer>
    </div>
  );
}
