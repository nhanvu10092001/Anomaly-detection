'use client';

import React, { useEffect, useState } from 'react';
import { ExternalLink } from 'lucide-react';
import { TelemetryData } from '@/hooks/useWebSocketStream';
import { useI18n } from '@/lib/preferences';

interface Props {
  backendUrl: string;
  telemetry: TelemetryData | null;
  edgeOnline: boolean;
  telemetryWsUp: boolean;
  videoWsUp: boolean;
}

function Row({ name, ok, detail }: { name: string; ok: boolean | null; detail?: string }) {
  const { t } = useI18n();
  const dot = ok === null ? 'bg-zinc-600' : ok ? 'bg-emerald-500' : 'bg-red-500';
  return (
    <div className="flex items-center justify-between gap-3 py-2.5 border-b border-zinc-800/80 last:border-0">
      <span className="flex items-center gap-2.5 text-sm text-zinc-200">
        <span className={`w-2 h-2 rounded-full ${dot}`} />
        {t(name)}
      </span>
      <span className="text-xs font-mono text-zinc-400 text-right">{detail ?? (ok ? t('Hoạt động') : ok === null ? t('Đang kiểm tra') : t('Mất kết nối'))}</span>
    </div>
  );
}

export default function SystemHealth({ backendUrl, telemetry, edgeOnline, telemetryWsUp, videoWsUp }: Props) {
  const { t } = useI18n();
  const [api, setApi] = useState<{ ok: boolean | null; kafka: boolean | null; ms?: number }>({ ok: null, kafka: null });
  const host = backendUrl.replace(/^https?:\/\//, '').split(':')[0];

  useEffect(() => {
    let active = true;
    const check = async () => {
      const t0 = performance.now();
      try {
        const res = await fetch(`${backendUrl}/health`, { cache: 'no-store' });
        const json = await res.json();
        if (active) setApi({ ok: res.ok, kafka: Boolean(json.kafka_connected), ms: Math.round(performance.now() - t0) });
      } catch {
        if (active) setApi({ ok: false, kafka: null });
      }
    };
    check();
    const id = setInterval(check, 5000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [backendUrl]);

  const links = [
    { name: 'Swagger API', url: `${backendUrl}/docs` },
    { name: 'Grafana', url: `http://${host}:3001` },
    { name: 'Prometheus', url: `http://${host}:9090` },
    { name: 'Kafka UI', url: `http://${host}:8085` },
    { name: 'MinIO Console', url: `http://${host}:9001` }
  ];

  return (
    <div className="grid lg:grid-cols-2 gap-4">
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
        <h3 className="text-sm font-semibold text-zinc-100 mb-1">{t('Chuỗi kết nối end-to-end')}</h3>
        <p className="text-xs text-zinc-500 mb-2">Edge → Backend → Kafka → Dashboard</p>
        <Row name={t('Thiết bị biên (Edge Agent)')} ok={edgeOnline} detail={edgeOnline ? `${telemetry?.device_id ?? 'edge'} · ${telemetry?.fps?.toFixed(1) ?? 0} FPS` : t('Không có telemetry > 3s')} />
        <Row name="Camera" ok={telemetry ? telemetry.camera_connected !== false : null} />
        <Row name="Backend REST API" ok={api.ok} detail={api.ms ? `${api.ms} ms` : undefined} />
        <Row name="Kafka Consumer" ok={api.kafka} />
        <Row name="WebSocket Telemetry" ok={telemetryWsUp} />
        <Row name="WebSocket Video" ok={videoWsUp} />
      </section>

      <div className="flex flex-col gap-4">
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <h3 className="text-sm font-semibold text-zinc-100 mb-3">{t('Pipeline AI trên thiết bị biên')}</h3>
          {[
            { s: 'Stage 0 · Person Gate', v: telemetry?.latency_stage0_ms, d: 2 },
            { s: 'Stage 1 · YOLOv8n-Pose + Tracker', v: telemetry?.latency_stage1_ms, d: 1 },
            { s: 'Stage 2 · Temporal Fall Detection', v: telemetry?.latency_stage2_ms, d: 2 }
          ].map((x) => (
            <div key={x.s} className="flex justify-between py-1.5 text-xs">
              <span className="text-zinc-300">{x.s}</span>
              <span className="font-mono tabular-nums text-zinc-400">{x.v !== undefined ? `${x.v.toFixed(x.d)} ms` : '—'}</span>
            </div>
          ))}
          <p className="mt-2 text-[11px] text-zinc-500">{t('Mô hình hiện tại:')} {telemetry?.active_model_name ?? t('chưa đồng bộ')}</p>
        </section>

        <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <h3 className="text-sm font-semibold text-zinc-100 mb-3">{t('Công cụ vận hành')}</h3>
          <div className="grid grid-cols-2 gap-2">
            {links.map((l) => (
              <a key={l.name} href={l.url} target="_blank" rel="noreferrer" className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2 text-xs text-zinc-300 hover:border-zinc-600 hover:text-zinc-50 transition-colors">
                {l.name}
                <ExternalLink className="w-3 h-3 text-zinc-500" />
              </a>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
