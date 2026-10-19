'use client';

import React, { useMemo } from 'react';
import { FallAlert } from '@/hooks/useWebSocketStream';
import { useI18n } from '@/lib/preferences';

const STATUS_LABEL: Record<string, string> = {
  UNRESOLVED: 'Chưa xử lý',
  CONFIRMED: 'Ngã thật',
  FALSE_ALARM: 'Báo động giả',
  RESOLVED: 'Đã xử lý'
};

function Kpi({ label, value, hint, tone = 'default' }: { label: string; value: string; hint?: string; tone?: 'default' | 'danger' | 'ok' }) {
  const color = tone === 'danger' ? 'text-red-400' : tone === 'ok' ? 'text-emerald-400' : 'text-zinc-50';
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
      <p className="text-xs text-zinc-400">{label}</p>
      <p className={`mt-1.5 text-3xl font-semibold tabular-nums ${color}`}>{value}</p>
      {hint && <p className="mt-1 text-[11px] text-zinc-500">{hint}</p>}
    </div>
  );
}

export default function AnalyticsPanel({ alerts }: { alerts: FallAlert[] }) {
  const { t } = useI18n();
  const stats = useMemo(() => {
    const now = Date.now() / 1000;
    const total = alerts.length;
    const unresolved = alerts.filter((a) => !a.acknowledged).length;
    const falseAlarm = alerts.filter((a) => a.status === 'FALSE_ALARM').length;
    const last24h = alerts.filter((a) => now - a.timestamp < 86400).length;
    const reviewed = alerts.filter((a) => a.status === 'CONFIRMED' || a.status === 'FALSE_ALARM').length;
    const precision = reviewed > 0 ? ((reviewed - falseAlarm) / reviewed) * 100 : null;

    // Phân bố 24 giờ gần nhất theo từng giờ
    const buckets = Array.from({ length: 24 }, (_, i) => {
      const end = now - (23 - i) * 3600;
      return { hour: new Date(end * 1000).getHours(), count: 0, start: end - 3600, end };
    });
    for (const a of alerts) {
      const b = buckets.find((x) => a.timestamp > x.start && a.timestamp <= x.end);
      if (b) b.count += 1;
    }

    const byModel: Record<string, number> = {};
    const byStatus: Record<string, number> = {};
    for (const a of alerts) {
      const m = a.model_used || t('không rõ');
      byModel[m] = (byModel[m] ?? 0) + 1;
      const s = a.status ?? (a.acknowledged ? 'RESOLVED' : 'UNRESOLVED');
      byStatus[s] = (byStatus[s] ?? 0) + 1;
    }
    return { total, unresolved, falseAlarm, last24h, precision, buckets, byModel, byStatus };
  }, [alerts]);

  const maxCount = Math.max(1, ...stats.buckets.map((b) => b.count));

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Kpi label={t('Tổng số sự cố')} value={String(stats.total)} hint={t('Trong danh sách đã tải (tối đa 100)')} />
        <Kpi label={t('24 giờ qua')} value={String(stats.last24h)} tone={stats.last24h > 0 ? 'danger' : 'ok'} />
        <Kpi label={t('Chưa xử lý')} value={String(stats.unresolved)} tone={stats.unresolved > 0 ? 'danger' : 'ok'} />
        <Kpi
          label={t('Độ chính xác cảnh báo')}
          value={stats.precision === null ? '—' : `${stats.precision.toFixed(0)}%`}
          hint={stats.precision === null ? t('Cần phân loại sự cố (Ngã thật / Báo giả)') : `${stats.falseAlarm} ${t('báo động giả')}`}
          tone="ok"
        />
      </div>

      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
        <h3 className="text-sm font-semibold text-zinc-100">{t('Sự cố theo giờ (24 giờ gần nhất)')}</h3>
        <div className="mt-4 flex items-end gap-1 h-36" role="img" aria-label={t('Biểu đồ cột số sự cố theo giờ')}>
          {stats.buckets.map((b, i) => (
            <div key={i} className="flex-1 flex flex-col items-center justify-end gap-1 h-full group">
              <span className="text-[10px] text-zinc-400 opacity-0 group-hover:opacity-100 tabular-nums">{b.count}</span>
              <div
                className={`w-full rounded-t ${b.count ? 'bg-red-500' : 'bg-zinc-800'}`}
                style={{ height: `${Math.max(4, (b.count / maxCount) * 100)}%` }}
                title={`${b.hour}h: ${b.count} ${t('sự cố')}`}
              />
              <span className="text-[9px] text-zinc-600 tabular-nums">{i % 3 === 0 ? `${b.hour}h` : ''}</span>
            </div>
          ))}
        </div>
      </section>

      <div className="grid md:grid-cols-2 gap-3">
        {[
          { title: t('Theo trạng thái xử lý'), data: stats.byStatus, label: (k: string) => t(STATUS_LABEL[k] ?? k) },
          { title: t('Theo mô hình phát hiện'), data: stats.byModel, label: (k: string) => t(k) }
        ].map((g) => (
          <section key={g.title} className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <h3 className="text-sm font-semibold text-zinc-100">{g.title}</h3>
            <div className="mt-3 flex flex-col gap-2.5">
              {Object.entries(g.data).length === 0 && <p className="text-xs text-zinc-500">{t('Chưa có dữ liệu.')}</p>}
              {Object.entries(g.data).map(([k, v]) => (
                <div key={k}>
                  <div className="flex justify-between text-xs text-zinc-300 mb-1">
                    <span className="truncate pr-2">{g.label(k)}</span>
                    <span className="tabular-nums text-zinc-400">{v}</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                    <div className="h-full bg-sky-500" style={{ width: `${(v / Math.max(1, stats.total)) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
