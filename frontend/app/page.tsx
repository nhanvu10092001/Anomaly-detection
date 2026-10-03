'use client';

import React from 'react';
import { Activity, ShieldCheck, Radio } from 'lucide-react';
import { useWebSocketStream } from '@/hooks/useWebSocketStream';
import VideoPlayer from '@/components/VideoPlayer';
import TelemetryChart from '@/components/TelemetryChart';
import MetricsHUD from '@/components/MetricsHUD';
import ModelSwitcher from '@/components/ModelSwitcher';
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
    switchModel,
    triggerFall,
    acknowledgeAlert
  } = useWebSocketStream(backendUrl);

  const status = telemetry?.status ?? 'NORMAL';
  const anomalyScore = telemetry?.anomaly_score ?? 0;
  const threshold = telemetry?.threshold ?? 0.023158;
  const activeModelKey = telemetry?.active_model_key ?? 'int8_quantized';
  const isSynthetic = telemetry?.is_synthetic ?? false;
  const deviceId = telemetry?.device_id ?? 'edge-device-01';

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-cyan-500 selection:text-slate-950">
      {/* Header bar */}
      <header className="border-b border-slate-800/80 bg-slate-950/70 backdrop-blur-md sticky top-0 z-30 px-6 py-4">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3">
          <div className="flex items-center gap-3">
            <div className="p-2.5 bg-cyan-500/10 rounded-xl text-cyan-400 border border-cyan-500/20 shadow-[0_0_15px_rgba(6,182,212,0.15)]">
              <Activity className="w-6 h-6 animate-pulse" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-extrabold tracking-tight text-slate-100">
                  Edge AIoT Fall Detection System
                </h1>
                <span className="text-[10px] uppercase font-mono font-bold tracking-wider px-2 py-0.5 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800">
                  Kafka + MinIO + DB
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Stage 1 YOLO-Pose + Stage 2 Student INT8 Anomaly Detection on Edge Device ({deviceId})
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800">
              <Radio className={`w-3.5 h-3.5 ${isConnected ? 'text-emerald-400 animate-pulse' : 'text-slate-500'}`} />
              <span className="text-slate-300 font-mono">
                {isConnected ? `Edge Gateway: Connected (${deviceId})` : 'Edge Gateway: Offline'}
              </span>
            </div>

            <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800 text-slate-300">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span>AIoT Project</span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content Dashboard */}
      <main className="max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col gap-5 flex-1">
        {/* Banner cảnh báo khẩn cấp */}
        <AlertBanner
          status={status}
          anomalyScore={anomalyScore}
          threshold={threshold}
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Cột trái: Video Player & Telemetry Chart */}
          <div className="lg:col-span-7 xl:col-span-8 flex flex-col gap-5">
            <VideoPlayer
              frameUrl={frameUrl}
              status={status}
              isConnected={isConnected}
              isSynthetic={isSynthetic}
            />

            <TelemetryChart
              scoreHistory={scoreHistory}
              threshold={threshold}
              currentScore={anomalyScore}
              status={status}
            />
          </div>

          {/* Cột phải: Control Switcher & Edge Metrics HUD */}
          <div className="lg:col-span-5 xl:col-span-4 flex flex-col gap-5">
            <MetricsHUD telemetry={telemetry} />

            <ModelSwitcher
              activeModelKey={activeModelKey}
              onSwitchModel={switchModel}
              onTriggerFall={() => triggerFall(3.0)}
              status={status}
            />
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
        AIoT Project: Edge AI Fall Detection with Kafka Event Streaming, MinIO Object Storage & PostgreSQL
      </footer>
    </div>
  );
}
