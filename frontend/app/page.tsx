'use client';

import React from 'react';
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
    cameraState,
    cameraError,
    retryCamera,
    triggerFallSimulation,
    switchModel,
    availableModels,
    isSwitchingModel,
    isSimulatingFall,
    alerts,
    latestAlert,
    acknowledgeAlert,
    backendUrl: resolvedBackendUrl
  } = useWebSocketStream(backendUrl);

  const status = telemetry?.status ?? 'NORMAL';
  const anomalyScore = telemetry?.anomaly_score ?? 0;
  const threshold = telemetry?.threshold ?? 0.5;
  const modelName = telemetry?.active_model_name;
  const unresolvedCount = alerts.filter((a) => !a.acknowledged).length;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col font-sans selection:bg-zinc-700 selection:text-white">
      {/* Thanh điều hướng trên cùng (Top Operational Bar) */}
      <header className="border-b border-zinc-800 bg-zinc-950 sticky top-0 z-30 px-4 sm:px-6 h-14 flex items-center">
        <div className="max-w-7xl w-full mx-auto flex justify-between items-center gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex items-center gap-2">
              <span
                className={`w-2.5 h-2.5 rounded-full shrink-0 ${
                  status === 'FALL_DETECTED'
                    ? 'bg-red-500'
                    : isConnected
                      ? 'bg-emerald-500'
                      : 'bg-zinc-600'
                }`}
              />
              <h1 className="text-sm sm:text-base font-semibold tracking-tight text-zinc-100 truncate">
                Giám sát phát hiện té ngã
              </h1>
            </div>
            <span className="hidden md:inline text-zinc-700">/</span>
            <span className="hidden md:inline text-xs text-zinc-400 font-mono truncate">
              {modelName || 'Đang đồng bộ cấu hình từ thiết bị biên...'}
            </span>
          </div>

          <div className="flex items-center gap-2.5 text-xs shrink-0">
            {unresolvedCount > 0 && (
              <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded bg-red-950/90 border border-red-800 text-red-300 font-mono tabular-nums">
                <span>Sự cố chờ xử lý:</span>
                <strong className="text-white">{unresolvedCount}</strong>
              </div>
            )}

            <div className="flex items-center gap-2 px-2.5 py-1 rounded bg-zinc-900 border border-zinc-800 font-mono">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  isConnected ? 'bg-emerald-500' : 'bg-red-500'
                }`}
              />
              <span className="text-zinc-300">
                {isConnected ? 'Trực tuyến' : 'Mất kết nối'}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Nội dung chính (2-Tier Operational Layout) */}
      <main className="max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col gap-4 flex-1">
        {/* Thanh cảnh báo sự cố khẩn cấp (chỉ hiển thị khi phát hiện ngã) */}
        <AlertBanner
          status={status}
          anomalyScore={anomalyScore}
          threshold={threshold}
          onAcknowledgeLatest={
            latestAlert && !latestAlert.acknowledged
              ? () => acknowledgeAlert(latestAlert.event_id)
              : undefined
          }
        />

        {/* TẦNG 1: Giám sát trực tiếp (Camera + Biểu đồ) & Cột Thông số/Điều khiển */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
          {/* Cột Trái (8 cột): Màn hình Camera & Biểu đồ chuỗi thời gian */}
          <div className="lg:col-span-7 xl:col-span-8 flex flex-col gap-4">
            <VideoPlayer
              frameUrl={frameUrl}
              telemetry={telemetry}
              status={status}
              isConnected={isConnected}
              cameraState={cameraState}
              cameraError={cameraError}
              fps={telemetry?.fps}
              isSimulatingFall={isSimulatingFall}
              onRetryCamera={retryCamera}
              onSimulateFall={() => triggerFallSimulation(4.0)}
            />

            <TelemetryChart
              scoreHistory={scoreHistory}
              threshold={threshold}
              currentScore={anomalyScore}
              status={status}
            />
          </div>

          {/* Cột Phải (4 cột): Hiệu năng, Đổi mô hình AI & Danh sách người trong khung hình */}
          <div className="lg:col-span-5 xl:col-span-4">
            <MetricsHUD
              telemetry={telemetry}
              availableModels={availableModels}
              isSwitchingModel={isSwitchingModel}
              onSwitchModel={switchModel}
            />
          </div>
        </div>

        {/* TẦNG 2: Bảng quản lý nhật ký sự cố */}
        <EventLogsTable
          alerts={alerts}
          backendUrl={resolvedBackendUrl}
          onAcknowledge={acknowledgeAlert}
        />
      </main>
    </div>
  );
}

