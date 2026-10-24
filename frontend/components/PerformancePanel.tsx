'use client';

import React, { useMemo } from 'react';
import { PerfSample, TelemetryData } from '@/hooks/useWebSocketStream';
import { useI18n } from '@/lib/preferences';

const FRAME_BUDGET_MS = 100; // 10 Hz -> mỗi khung hình có tối đa 100 ms
const RAM_BUDGET_MB = 2048; // thiết bị biên mục tiêu: 2 GB RAM

const STAGES = [
  { key: 's0' as const, label: 'Stage 0 · Person Gate', fill: 'fill-zinc-500', dot: 'bg-zinc-500' },
  { key: 's1' as const, label: 'Stage 1 · YOLOv8n-Pose', fill: 'fill-sky-500', dot: 'bg-sky-500' },
  { key: 's2' as const, label: 'Stage 2 · Temporal 1D-CNN', fill: 'fill-emerald-500', dot: 'bg-emerald-500' }
];

function quantile(values: number[], q: number): number {
  if (!values.length) return 0;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))];
}

function fmtFlops(f?: number): string {
  if (f === undefined) return '—';
  if (f >= 1e9) return `${(f / 1e9).toFixed(2)} GFLOPs`;
  if (f >= 1e6) return `${(f / 1e6).toFixed(2)} MFLOPs`;
  return `${(f / 1e3).toFixed(1)} KFLOPs`;
}

function fmtCount(n?: number): string {
  if (n === undefined) return '—';
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} K`;
  return String(n);
}

type Tone = 'ok' | 'warn' | 'bad' | 'none';
const TONE: Record<Tone, string> = { ok: 'text-emerald-400', warn: 'text-amber-400', bad: 'text-red-400', none: 'text-zinc-50' };

function Card({ title, value, unit, sub, tone = 'none', children }: { title: string; value: string; unit?: string; sub?: string; tone?: Tone; children?: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 flex flex-col gap-1.5">
      <p className="text-xs text-zinc-400">{title}</p>
      <p className={`text-3xl font-semibold tabular-nums ${TONE[tone]}`}>
        {value}
        {unit && <span className="ml-1 text-sm font-normal text-zinc-500">{unit}</span>}
      </p>
      {sub && <p className="text-[11px] text-zinc-500 leading-snug">{sub}</p>}
      {children}
    </div>
  );
}

function LineChart({ data, stroke, ceil, budget }: { data: number[]; stroke: string; ceil?: number; budget?: number }) {
  const W = 300, H = 80;
  const top = Math.max(ceil ?? 0, ...data, budget ?? 0, 1) * 1.1;
  const pts = data.map((v, i) => `${(i / Math.max(1, data.length - 1)) * W},${H - (v / top) * H}`).join(' ');
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="w-full h-24" role="img">
      {[0.25, 0.5, 0.75].map((g) => (
        <line key={g} x1="0" x2={W} y1={H * g} y2={H * g} className="stroke-zinc-800" strokeWidth="1" vectorEffect="non-scaling-stroke" />
      ))}
      {budget !== undefined && (
        <line x1="0" x2={W} y1={H - (budget / top) * H} y2={H - (budget / top) * H} className="stroke-amber-500" strokeDasharray="4 3" strokeWidth="1" vectorEffect="non-scaling-stroke" />
      )}
      {data.length > 1 && <polyline points={pts} fill="none" className={stroke} strokeWidth="1.8" vectorEffect="non-scaling-stroke" />}
    </svg>
  );
}

function StackedLatency({ samples }: { samples: PerfSample[] }) {
  const W = 300, H = 90, N = 60;
  const data = samples.slice(-N);
  const top = Math.max(FRAME_BUDGET_MS, ...data.map((d) => d.total || d.s0 + d.s1 + d.s2)) * 1.1;
  const bw = W / N;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="w-full h-28" role="img">
      {data.map((d, i) => {
        let y = H;
        return (
          <g key={d.ts}>
            {STAGES.map((st) => {
              const h = (d[st.key] / top) * H;
              y -= h;
              return <rect key={st.key} x={(N - data.length + i) * bw} y={y} width={Math.max(1, bw - 0.8)} height={Math.max(0, h)} className={st.fill} />;
            })}
          </g>
        );
      })}
      <line x1="0" x2={W} y1={H - (FRAME_BUDGET_MS / top) * H} y2={H - (FRAME_BUDGET_MS / top) * H} className="stroke-amber-500" strokeDasharray="4 3" strokeWidth="1" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

interface Props {
  telemetry: TelemetryData | null;
  history: PerfSample[];
  edgeOnline: boolean;
}

export default function PerformancePanel({ telemetry, history, edgeOnline }: Props) {
  const { t } = useI18n();

  const m = useMemo(() => {
    const totals = history.map((h) => h.total);
    const fps = history.map((h) => h.fps);
    const avg = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
    return {
      p50: quantile(totals, 0.5),
      p95: quantile(totals, 0.95),
      fpsAvg: avg(fps),
      fpsMin: fps.length ? Math.min(...fps) : 0,
      stageAvg: STAGES.map((s) => avg(history.map((h) => h[s.key]))),
      stageP95: STAGES.map((s) => quantile(history.map((h) => h[s.key]), 0.95)),
      ram: history.map((h) => h.ram ?? 0).filter((v) => v > 0)
    };
  }, [history]);

  const personCount = telemetry?.person_count ?? 0;
  const fpsNow = telemetry?.fps ?? 0;
  const latNow = telemetry?.latency_total_ms ?? 0;
  const ramNow = telemetry?.ram_mb;
  const stats = telemetry?.model_stats ?? {};
  const activeKey = telemetry?.active_model_key ?? '';
  const activeFlops = stats[activeKey]?.flops;

  const latTone: Tone = !history.length ? 'none' : m.p95 > FRAME_BUDGET_MS ? 'bad' : m.p95 > FRAME_BUDGET_MS * 0.8 ? 'warn' : 'ok';
  const fpsTone: Tone = !history.length ? 'none' : fpsNow >= 9 ? 'ok' : fpsNow >= 6 ? 'warn' : 'bad';
  const ramPct = ramNow !== undefined ? (ramNow / RAM_BUDGET_MB) * 100 : 0;
  const ramTone: Tone = ramNow === undefined ? 'none' : ramPct > 80 ? 'bad' : ramPct > 60 ? 'warn' : 'ok';

  const rows = [
    { name: 'Stage 0 · Person Gate', key: 'person_gate' },
    { name: 'Stage 1 · YOLOv8n-Pose', key: 'yolov8n-pose' },
    ...Object.entries(telemetry?.available_models ?? {}).map(([key, v]) => ({ name: `Stage 2 · ${v.name.split(' (')[0]}`, key, threshold: v.threshold }))
  ];

  return (
    <div className="flex flex-col gap-4">
      {!edgeOnline && (
        <p role="status" className="rounded-lg border border-zinc-800 bg-zinc-900/70 px-4 py-3 text-sm text-zinc-400">
          {t('Chưa có dữ liệu hiệu năng: thiết bị biên đang ngoại tuyến.')}
        </p>
      )}

      <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
        <Card
          title={t('Độ trễ (Latency) / khung hình')}
          value={latNow.toFixed(1)}
          unit="ms"
          tone={latTone}
          sub={`p50 ${m.p50.toFixed(1)} · p95 ${m.p95.toFixed(1)} ms — ${t('ngân sách')} ${FRAME_BUDGET_MS} ms @10 Hz`}
        />
        <Card
          title={t('Thông lượng (Throughput)')}
          value={fpsNow.toFixed(1)}
          unit="FPS"
          tone={fpsTone}
          sub={`${t('trung bình')} ${m.fpsAvg.toFixed(1)} · ${t('thấp nhất')} ${m.fpsMin.toFixed(1)} · ≈ ${(fpsNow * personCount).toFixed(1)} ${t('lượt suy luận Stage 2/giây')}`}
        />
        <Card
          title={t('Bộ nhớ RAM (tiến trình Edge)')}
          value={ramNow !== undefined ? ramNow.toFixed(0) : '—'}
          unit="MB"
          tone={ramTone}
          sub={ramNow !== undefined ? `${ramPct.toFixed(0)}% ${t('của mục tiêu')} ${RAM_BUDGET_MB / 1024} GB${telemetry?.ram_percent ? ` · ${t('hệ thống')} ${telemetry.ram_percent}%` : ''}` : t('Edge chưa gửi ram_mb — cần cập nhật pipeline.py')}
        >
          {ramNow !== undefined && (
            <div className="h-1.5 rounded-full bg-zinc-800 overflow-hidden mt-1">
              <div className={`h-full ${ramTone === 'bad' ? 'bg-red-500' : ramTone === 'warn' ? 'bg-amber-500' : 'bg-emerald-500'}`} style={{ width: `${Math.min(100, ramPct)}%` }} />
            </div>
          )}
        </Card>
        <Card
          title={t('Chi phí tính toán (FLOPs)')}
          value={activeFlops !== undefined ? fmtFlops(activeFlops).split(' ')[0] : '—'}
          unit={activeFlops !== undefined ? fmtFlops(activeFlops).split(' ')[1] : undefined}
          sub={activeFlops !== undefined ? `Stage 2 · ${telemetry?.active_model_name?.split(' (')[0] ?? activeKey}` : t('Chưa đo — chạy ml_pipeline/measure_model_stats.py')}
        />
      </div>

      <div className="grid lg:grid-cols-2 gap-4">
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-baseline justify-between">
            <h3 className="text-sm font-semibold text-zinc-100">{t('Độ trễ theo từng tầng (60 mẫu gần nhất)')}</h3>
            <span className="text-[10px] text-amber-500 font-mono">- - {FRAME_BUDGET_MS} ms</span>
          </div>
          <StackedLatency samples={history} />
          <div className="mt-3 flex flex-col gap-1.5">
            {STAGES.map((st, i) => (
              <div key={st.key} className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-2 text-zinc-300">
                  <span className={`w-2 h-2 rounded-sm ${st.dot}`} />
                  {st.label}
                </span>
                <span className="font-mono tabular-nums text-zinc-400">
                  {t('TB')} {m.stageAvg[i].toFixed(2)} · p95 {m.stageP95[i].toFixed(2)} ms
                </span>
              </div>
            ))}
          </div>
        </section>

        <div className="flex flex-col gap-4">
          <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <h3 className="text-sm font-semibold text-zinc-100">{t('Thông lượng theo thời gian (FPS)')}</h3>
            <LineChart data={history.map((h) => h.fps)} stroke="stroke-sky-500" ceil={12} />
          </section>
          <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <h3 className="text-sm font-semibold text-zinc-100">{t('RAM theo thời gian (MB)')}</h3>
            {m.ram.length > 1 ? <LineChart data={m.ram} stroke="stroke-emerald-500" budget={RAM_BUDGET_MB} /> : <p className="mt-3 text-xs text-zinc-500">{t('Chưa có dữ liệu.')}</p>}
          </section>
        </div>
      </div>

      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 overflow-x-auto">
        <h3 className="text-sm font-semibold text-zinc-100 mb-3">{t('Chi phí từng mô hình (đo offline từ file ONNX)')}</h3>
        <table className="w-full text-xs min-w-[520px]">
          <thead>
            <tr className="text-left text-zinc-500 border-b border-zinc-800">
              <th className="py-2 pr-3 font-medium">{t('Mô hình')}</th>
              <th className="py-2 pr-3 font-medium">{t('Kích thước')}</th>
              <th className="py-2 pr-3 font-medium">{t('Tham số')}</th>
              <th className="py-2 pr-3 font-medium">FLOPs</th>
              <th className="py-2 font-medium">{t('Ngưỡng')}</th>
            </tr>
          </thead>
          <tbody className="text-zinc-300 font-mono tabular-nums">
            {rows.map((r) => {
              const st = stats[r.key];
              const isActive = r.key === activeKey;
              return (
                <tr key={r.key} className="border-b border-zinc-800/70 last:border-0">
                  <td className="py-2 pr-3 font-sans">
                    {r.name}
                    {isActive && <span className="ml-2 px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 text-[10px]">{t('Đang dùng')}</span>}
                  </td>
                  <td className="py-2 pr-3">{st?.size_bytes ? `${(st.size_bytes / 1024).toFixed(1)} KB` : '—'}</td>
                  <td className="py-2 pr-3">{fmtCount(st?.params)}</td>
                  <td className="py-2 pr-3">{fmtFlops(st?.flops)}</td>
                  <td className="py-2">{'threshold' in r && r.threshold !== undefined ? r.threshold.toFixed(4) : '—'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
    </div>
  );
}
