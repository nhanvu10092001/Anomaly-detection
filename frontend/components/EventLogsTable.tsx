'use client';

import React, { useState } from 'react';
import { ShieldAlert, Image as ImageIcon, CheckCircle, Clock, ExternalLink, X } from 'lucide-react';
import { FallAlert } from '@/hooks/useWebSocketStream';

interface EventLogsTableProps {
  alerts: FallAlert[];
  backendUrl?: string;
  onAcknowledge: (eventId: string) => void;
}

function resolveSnapshotUrl(url: string | undefined, backendUrl: string): string {
  if (!url) return '';
  if (url.startsWith('/')) {
    return `${backendUrl.replace(/\/$/, '')}${url}`;
  }
  return url;
}

export default function EventLogsTable({
  alerts,
  backendUrl = 'http://localhost:8000',
  onAcknowledge
}: EventLogsTableProps) {
  const [selectedSnapshot, setSelectedSnapshot] = useState<string | null>(null);

  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-lg flex flex-col gap-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="p-2 bg-rose-500/10 rounded-xl text-rose-400 border border-rose-500/20">
            <ShieldAlert className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-slate-100 flex items-center gap-2">
              Lịch Sử Sự Cố Té Ngã (Kafka + PostgreSQL + MinIO)
              <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 font-mono">
                {alerts.length} sự kiện
              </span>
            </h2>
            <p className="text-xs text-slate-400">
              Sự cố được Kafka Worker ghi nhận vào DB và tải ảnh trực tiếp từ MinIO Storage
            </p>
          </div>
        </div>
      </div>

      {/* Table */}
      {alerts.length === 0 ? (
        <div className="py-12 flex flex-col items-center justify-center text-slate-500 gap-2 border border-dashed border-slate-800 rounded-xl">
          <CheckCircle className="w-8 h-8 text-emerald-500/60" />
          <p className="text-sm font-medium">Chưa có sự cố té ngã nào được ghi nhận</p>
          <p className="text-xs text-slate-600">Hệ thống đang hoạt động an toàn ở trạng thái bình thường.</p>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-slate-800/80">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="bg-slate-950/60 text-slate-400 uppercase font-mono tracking-wider border-b border-slate-800">
              <tr>
                <th className="py-3 px-4">Thời gian</th>
                <th className="py-3 px-4">Thiết bị biên</th>
                <th className="py-3 px-4">Điểm Anomaly</th>
                <th className="py-3 px-4">Mô hình AI</th>
                <th className="py-3 px-4">Ảnh MinIO</th>
                <th className="py-3 px-4">Trạng thái</th>
                <th className="py-3 px-4 text-right">Thao tác</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {alerts.map((item) => {
                const dateStr = new Date(item.timestamp * 1000).toLocaleTimeString('vi-VN', {
                  hour: '2-digit',
                  minute: '2-digit',
                  second: '2-digit'
                });
                const resolvedSnap = resolveSnapshotUrl(item.snapshot_url, backendUrl);

                return (
                  <tr key={item.event_id} className="hover:bg-slate-800/30 transition-colors">
                    <td className="py-3 px-4 font-mono flex items-center gap-1.5 text-slate-300">
                      <Clock className="w-3.5 h-3.5 text-slate-500" />
                      {dateStr}
                    </td>
                    <td className="py-3 px-4 font-mono font-medium text-cyan-400">
                      {item.device_id}
                    </td>
                    <td className="py-3 px-4 font-mono">
                      <span className="text-rose-400 font-bold">{item.anomaly_score.toFixed(4)}</span>
                      <span className="text-slate-500 text-[10px] ml-1">(&gt; {item.threshold.toFixed(4)})</span>
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-400">
                      {item.model_used || 'supervised_classifier'}
                    </td>
                    <td className="py-3 px-4">
                      {resolvedSnap ? (
                        <div
                          className="relative w-16 h-12 rounded overflow-hidden cursor-pointer border border-slate-700 hover:border-cyan-500 transition-colors"
                          onClick={() => setSelectedSnapshot(resolvedSnap)}
                        >
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={resolvedSnap}
                            alt="Snapshot"
                            className="object-cover w-full h-full"
                          />
                        </div>
                      ) : (
                        <span className="text-slate-600 text-[11px]">Không có</span>
                      )}
                    </td>
                    <td className="py-3 px-4">
                      {item.acknowledged ? (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-800/60">
                          <CheckCircle className="w-3 h-3" />
                          Đã xử lý
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-rose-950/80 text-rose-400 border border-rose-800/60 animate-pulse">
                          Chưa xử lý
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right">
                      {!item.acknowledged && (
                        <button
                          onClick={() => onAcknowledge(item.event_id)}
                          className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] font-medium transition-colors"
                        >
                          Xác nhận
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Modal hiển thị Snapshot MinIO */}
      {selectedSnapshot && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-2xl max-w-2xl w-full p-4 shadow-2xl flex flex-col gap-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <div className="flex items-center gap-2 text-sm font-bold text-slate-200">
                <ImageIcon className="w-4 h-4 text-cyan-400" />
                <span>Ảnh Snapshot Lưu Trữ Trên MinIO Storage</span>
              </div>
              <button
                onClick={() => setSelectedSnapshot(null)}
                className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-slate-200"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="relative rounded-xl overflow-hidden bg-black flex items-center justify-center min-h-[300px]">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={selectedSnapshot}
                alt="MinIO Fall Snapshot"
                className="max-h-[500px] w-auto object-contain rounded-lg"
                onError={(e) => {
                  (e.target as HTMLImageElement).src = 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200" viewBox="0 0 300 200"><rect width="300" height="200" fill="%231e293b"/><text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" fill="%2394a3b8" font-family="sans-serif" font-size="14">Không thể tải ảnh từ MinIO</text></svg>';
                }}
              />
            </div>

            <div className="flex items-center justify-between text-xs text-slate-400 pt-1">
              <span className="font-mono truncate max-w-md">{selectedSnapshot}</span>
              <a
                href={selectedSnapshot}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-cyan-400 hover:underline"
              >
                Mở link gốc
                <ExternalLink className="w-3 h-3" />
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
