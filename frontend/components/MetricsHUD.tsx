'use client';

import React from 'react';
import { Check, Users } from 'lucide-react';
import { ModelInfo, TelemetryData } from '@/hooks/useWebSocketStream';
import { useI18n } from '@/lib/preferences';

interface MetricsHUDProps {
  telemetry: TelemetryData | null;
  availableModels: Record<string, ModelInfo>;
  isSwitchingModel?: boolean;
  onSwitchModel?: (modelKey: string) => void;
}

export default function MetricsHUD({
  telemetry,
  availableModels,
  isSwitchingModel = false,
  onSwitchModel
}: MetricsHUDProps) {
  const { t } = useI18n();
  const fps = telemetry?.fps ?? 0;
  const totalLat = telemetry?.latency_total_ms ?? 0;
  const stage0Lat = telemetry?.latency_stage0_ms ?? 0;
  const stage1Lat = telemetry?.latency_stage1_ms ?? 0;
  const stage2Lat = telemetry?.latency_stage2_ms ?? 0;
  const activeKey = telemetry?.active_model_key || 'supervised_classifier';
  const persons = telemetry?.persons ?? [];

  const sumStages = Math.max(0.01, stage0Lat + stage1Lat + stage2Lat);
  const s0Pct = Math.min(100, Math.max(0, (stage0Lat / sumStages) * 100));
  const s1Pct = Math.min(100, Math.max(0, (stage1Lat / sumStages) * 100));
  const s2Pct = Math.max(0, 100 - s0Pct - s1Pct);

  const fpsStatusColor =
    fps >= 8 ? 'text-emerald-400' : fps >= 5 ? 'text-amber-400' : 'text-zinc-300';

  return (
    <div className="flex flex-col gap-4 h-full">
      

      {/* Khối 2: Cấu hình Mô hình phát hiện ngã (Stage 2 Hot-Switch) */}
      <section className="bg-zinc-900 border border-zinc-800 rounded-lg p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between border-b border-zinc-800 pb-2.5">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">
              {t('Mô hình phát hiện')}
            </h2>
            <p className="text-[11px] text-zinc-500">
              {t('Chọn để chuyển đổi trực tiếp mô hình trên thiết bị biên')}
            </p>
          </div>
          {isSwitchingModel && (
            <span className="text-[11px] font-mono text-amber-400">
              {t('Đang nạp...')}
            </span>
          )}
        </div>

        <div className="flex flex-col gap-2">
          {Object.entries(availableModels).map(([key, info]) => {
            const isSelected = key === activeKey;
            return (
              <button
                key={key}
                type="button"
                disabled={isSwitchingModel || isSelected}
                onClick={() => onSwitchModel?.(key)}
                className={`w-full text-left p-2.5 rounded-md border transition-colors flex items-start justify-between gap-2 ${
                  isSelected
                    ? 'bg-zinc-800/90 border-zinc-600 text-zinc-100 cursor-default'
                    : 'bg-zinc-950/60 border-zinc-800/90 text-zinc-400 hover:bg-zinc-800/40 hover:border-zinc-700 cursor-pointer'
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-zinc-100 truncate">
                      {info.name}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 mt-1 text-[11px] font-mono tabular-nums text-zinc-400">
                    <span>{t('Kích thước:')} {info.size_str}</span>
                    <span>•</span>
                    <span>{t('Ngưỡng:')} {info.threshold.toFixed(4)}</span>
                  </div>
                </div>

                <span
                  className={`shrink-0 mt-0.5 px-2 py-0.5 rounded text-[10px] font-mono font-medium inline-flex items-center gap-1 ${
                    isSelected
                      ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                      : 'bg-zinc-900 text-zinc-500 border border-zinc-800'
                  }`}
                >
                  {isSelected ? (
                    <>
                      <Check className="w-3 h-3" />
                      {t('Đang dùng')}
                    </>
                  ) : (
                    t('Chọn')
                  )}
                </span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Khối 3: Danh sách đối tượng đang theo dõi trong khung hình */}
      <section className="bg-zinc-900 border border-zinc-800 rounded-lg p-4 flex flex-col gap-3 flex-1 min-h-0">
        <div className="flex items-center justify-between border-b border-zinc-800 pb-2.5">
          <div className="flex items-center gap-2">
            <Users className="w-4 h-4 text-zinc-400" />
            <h2 className="text-sm font-semibold text-zinc-100">
              {t('Đối tượng đang theo dõi')}
            </h2>
          </div>
          <span className="text-xs font-mono tabular-nums text-zinc-400">
            {persons.length} {t('người')}
          </span>
        </div>

        {persons.length === 0 ? (
          <div className="flex-1 flex items-center justify-center p-5 text-center text-xs text-zinc-500 bg-zinc-950/50 rounded-md border border-zinc-800/70">
            {telemetry?.stage0_person_present === false
              ? t('Không phát hiện người trong khung hình (Stage 0 đang tạm ngưng Pose).')
              : t('Chưa có đối tượng nào được ghi nhận trong khung hình.')}
          </div>
        ) : (
          <div className="flex flex-col gap-2 overflow-y-auto flex-1 pr-1">
            {persons.map((p) => {
              const isPersonFall = p.status === 'FALL_DETECTED';
              const bufPct = Math.min(100, Math.round(((p.buffer_len ?? 0) / 30) * 100));
              return (
                <div
                  key={p.track_id}
                  className={`p-2.5 rounded-md border flex flex-col gap-1.5 text-xs ${
                    isPersonFall
                      ? 'bg-red-950/40 border-red-800 text-red-100'
                      : 'bg-zinc-950/70 border-zinc-800 text-zinc-200'
                  }`}
                >
                  <div className="flex items-center justify-between font-mono tabular-nums">
                    <span className="font-semibold">
                      {t('Đối tượng')} #{p.track_id}
                    </span>
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                        isPersonFall
                          ? 'bg-red-600 text-white'
                          : 'bg-zinc-800 text-emerald-400'
                      }`}
                    >
                      {isPersonFall ? t('PHÁT HIỆN NGÃ') : t('Bình thường')}
                    </span>
                  </div>

                  <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-zinc-400">
                    <span>{t('Điểm bất thường:')} <strong className="text-zinc-200">{p.anomaly_score.toFixed(4)}</strong></span>
                    <span>{t('Cửa sổ đệm:')} {p.buffer_len}/30 {t('mẫu')} ({bufPct}%)</span>
                  </div>

                  {p.raw_score !== undefined && (
                    <div className="mt-1 flex items-center justify-between text-[11px] font-mono tabular-nums text-zinc-500">
                      <span>
                        {t('Điểm thô:')} {p.raw_score.toFixed(3)} × {t('hệ số tư thế')} {(p.posture_factor ?? 1).toFixed(2)}
                      </span>
                      {p.over_count !== undefined && (
                        <span className="flex items-center gap-1.5" title={`${t('Chống nhiễu:')} ${p.over_count}/${p.debounce_window ?? 5} (${t('cần')} ${p.debounce_min ?? 3})`}>
                          {Array.from({ length: p.debounce_window ?? 5 }).map((_, i) => (
                            <span key={i} className={`w-1.5 h-1.5 rounded-full ${i < (p.over_count ?? 0) ? 'bg-red-500' : 'bg-zinc-700'}`} />
                          ))}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}

