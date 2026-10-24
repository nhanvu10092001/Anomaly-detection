'use client';

import React, { useState } from 'react';
import { Activity, BarChart3, Gauge, ListChecks, ServerCog } from 'lucide-react';
import { useWebSocketStream } from '@/hooks/useWebSocketStream';
import VideoPlayer from '@/components/VideoPlayer';
import TelemetryChart from '@/components/TelemetryChart';
import MetricsHUD from '@/components/MetricsHUD';
import AlertBanner from '@/components/AlertBanner';
import EventLogsTable from '@/components/EventLogsTable';
import AnalyticsPanel from '@/components/AnalyticsPanel';
import PerformancePanel from '@/components/PerformancePanel';
import SystemHealth from '@/components/SystemHealth';
import PreferenceToggles from '@/components/PreferenceToggles';
import { useI18n } from '@/lib/preferences';

type Tab = 'live' | 'incidents' | 'analytics' | 'performance' | 'system';

const TABS: { id: Tab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'live', label: 'Giám sát trực tiếp', icon: Activity },
  { id: 'incidents', label: 'Sự cố', icon: ListChecks },
  { id: 'analytics', label: 'Phân tích', icon: BarChart3 },
  { id: 'performance', label: 'Hiệu năng', icon: Gauge },
  { id: 'system', label: 'Hệ thống', icon: ServerCog }
];

export default function Home() {
  const { t } = useI18n();
  const [tab, setTab] = useState<Tab>('live');
  const s = useWebSocketStream(process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000');
  const { telemetry, alerts, latestAlert } = s;

  const status = s.edgeOnline ? (telemetry?.status ?? 'NORMAL') : 'NORMAL';
  const anomalyScore = telemetry?.anomaly_score ?? 0;
  const threshold = telemetry?.threshold ?? 0.58;
  const unresolved = alerts.filter((a) => !a.acknowledged).length;
  const displayStreamFps = s.streamFps > 0 ? s.streamFps : (telemetry?.stream_fps || telemetry?.fps);

  return (
    <div className="h-screen w-screen overflow-hidden bg-zinc-950 text-zinc-100 flex flex-col">
      {/* Header cố định */}
      <header className="shrink-0 border-b border-zinc-800 bg-zinc-950/90 backdrop-blur z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-12 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <span className={`w-2.5 h-2.5 rounded-full shrink-0 ${status === 'FALL_DETECTED' ? 'bg-red-500 animate-pulse' : s.edgeOnline ? 'bg-emerald-500' : 'bg-zinc-600'}`} />
            <h1 className="text-sm sm:text-base font-semibold tracking-tight truncate">{t('Trung tâm giám sát té ngã')}</h1>
            <span className="hidden md:inline text-xs text-zinc-500 font-mono truncate">{telemetry?.active_model_name ?? t('Đang đồng bộ thiết bị biên…')}</span>
          </div>
          <div className="flex items-center gap-2 text-xs shrink-0">
            <PreferenceToggles />
            {unresolved > 0 && (
              <button type="button" onClick={() => setTab('incidents')} className="px-2.5 py-1 rounded-md bg-red-950 border border-red-800 text-red-300 font-mono tabular-nums cursor-pointer">
                {unresolved} {t('chờ xử lý')}
              </button>
            )}
            <span className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-zinc-900 border border-zinc-800 font-mono">
              <span className={`w-1.5 h-1.5 rounded-full ${s.edgeOnline ? 'bg-emerald-500' : 'bg-red-500'}`} />
              {s.edgeOnline ? t('Edge trực tuyến') : t('Edge ngoại tuyến')}
            </span>
          </div>
        </div>
        <nav className="max-w-7xl mx-auto px-4 sm:px-6 flex gap-1 overflow-x-auto" aria-label={t('Điều hướng chính')}>
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              aria-current={tab === id ? 'page' : undefined}
              className={`flex items-center gap-2 px-3 py-2 text-xs sm:text-sm border-b-2 whitespace-nowrap cursor-pointer transition-colors ${
                tab === id ? 'border-sky-500 text-zinc-50' : 'border-transparent text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <Icon className="w-4 h-4" />
              {t(label)}
              {id === 'incidents' && unresolved > 0 && <span className="px-1.5 rounded bg-red-600 text-[10px] font-semibold text-white">{unresolved}</span>}
            </button>
          ))}
        </nav>
      </header>

      {/* Nội dung chính vừa khít màn hình */}
      <main className="max-w-7xl w-full mx-auto p-3 sm:p-4 flex flex-col gap-3 flex-1 min-h-0 overflow-hidden">
        <div className="shrink-0">
          <AlertBanner
            status={status}
            anomalyScore={anomalyScore}
            threshold={threshold}
            onAcknowledgeLatest={latestAlert && !latestAlert.acknowledged ? () => s.setEventStatus(latestAlert.event_id, 'CONFIRMED') : undefined}
          />
        </div>

        {/* Tab Giám sát trực tiếp */}
        {tab === 'live' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-stretch flex-1 min-h-0 overflow-hidden">
            <div className="lg:col-span-7 xl:col-span-8 flex flex-col gap-3 flex-1 min-h-0 overflow-hidden">
              <div className="flex-1 min-h-0 relative">
                <VideoPlayer
                  frameUrl={s.frameUrl}
                  telemetry={telemetry}
                  status={status}
                  isConnected={s.isConnected}
                  cameraState={s.cameraState}
                  cameraError={s.cameraError}
                  fps={displayStreamFps}
                  onRetryCamera={s.retryCamera}
                />
              </div>
              <div className="h-40 shrink-0">
                <TelemetryChart
                  scoreHistory={s.scoreHistory}
                  threshold={threshold}
                  currentScore={anomalyScore}
                  status={status}
                />
              </div>
            </div>
            <div className="lg:col-span-5 xl:col-span-4 flex flex-col h-full min-h-0 overflow-y-auto">
              <MetricsHUD
                telemetry={telemetry}
                availableModels={s.availableModels}
                isSwitchingModel={s.isSwitchingModel}
                onSwitchModel={s.switchModel}
              />
            </div>
          </div>
        )}

        {/* Các Tab khác */}
        {tab === 'incidents' && (
          <div className="flex-1 min-h-0 overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-900/50 p-2">
            <EventLogsTable alerts={alerts} backendUrl={s.backendUrl} onAcknowledge={s.acknowledgeAlert} onSetStatus={s.setEventStatus} />
          </div>
        )}

        {tab === 'analytics' && (
          <div className="flex-1 min-h-0 overflow-y-auto">
            <AnalyticsPanel alerts={alerts} />
          </div>
        )}

        {tab === 'performance' && (
          <div className="flex-1 min-h-0 overflow-y-auto">
            <PerformancePanel telemetry={telemetry} history={s.perfHistory} edgeOnline={s.edgeOnline} />
          </div>
        )}

        {tab === 'system' && (
          <div className="flex-1 min-h-0 overflow-y-auto">
            <SystemHealth backendUrl={s.backendUrl} telemetry={telemetry} edgeOnline={s.edgeOnline} telemetryWsUp={s.telemetryWsUp} videoWsUp={s.videoWsUp} />
          </div>
        )}
      </main>
    </div>
  );
}