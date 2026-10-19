'use client';

import React, { useState, useRef, useEffect } from 'react';
import { CheckCircle, ExternalLink, X, ZoomIn } from 'lucide-react';
import { FallAlert } from '@/hooks/useWebSocketStream';
import { useI18n } from '@/lib/preferences';

interface EventLogsTableProps {
  alerts: FallAlert[];
  backendUrl?: string;
  onAcknowledge: (eventId: string) => void;
  onSetStatus?: (eventId: string, status: 'CONFIRMED' | 'FALSE_ALARM' | 'RESOLVED') => void;
}

type FilterMode = 'all' | 'unresolved' | 'resolved';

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
  onAcknowledge,
  onSetStatus
}: EventLogsTableProps) {
  const { t, locale } = useI18n();
  const [selectedAlert, setSelectedAlert] = useState<FallAlert | null>(null);
  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  const unresolvedCount = alerts.filter((a) => !a.acknowledged).length;
  const resolvedCount = alerts.length - unresolvedCount;

  const filteredAlerts = alerts.filter((item) => {
    if (filterMode === 'unresolved') return !item.acknowledged;
    if (filterMode === 'resolved') return Boolean(item.acknowledged);
    return true;
  });

  // Mở/đóng <dialog> chuẩn HTML5 với showModal() và fallback light-dismiss
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (selectedAlert) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [selectedAlert]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => setSelectedAlert(null);
    dialog.addEventListener('close', handleClose);

    // Fallback cho các trình duyệt chưa hỗ trợ thuộc tính closedby="any"
    const handleBackdropClick = (event: MouseEvent) => {
      if ('closedBy' in HTMLDialogElement.prototype) return;
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const isDialogContent =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!isDialogContent) {
        dialog.close();
      }
    };

    dialog.addEventListener('click', handleBackdropClick);
    return () => {
      dialog.removeEventListener('close', handleClose);
      dialog.removeEventListener('click', handleBackdropClick);
    };
  }, []);

  const selectedSnapshotUrl = selectedAlert
    ? resolveSnapshotUrl(selectedAlert.snapshot_url, backendUrl)
    : '';

  return (
    <section className="bg-zinc-900 border border-zinc-800 rounded-lg p-4 flex flex-col gap-4">
      {/* Header & Bộ lọc trạng thái */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-zinc-800 pb-3">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-sm font-semibold text-zinc-100">
              {t('Nhật ký sự cố té ngã')}
            </h2>
            {unresolvedCount > 0 && (
              <span className="px-2 py-0.5 rounded bg-red-950 text-red-400 border border-red-800 text-[11px] font-mono tabular-nums font-medium">
                {unresolvedCount} {t('chưa xử lý')}
              </span>
            )}
          </div>
          <p className="text-xs text-zinc-500 mt-0.5">
            {t('Danh sách các sự kiện vượt ngưỡng bất thường được ghi nhận kèm ảnh hiện trường')}
          </p>
        </div>

        {/* Bộ lọc nhanh */}
        <div className="inline-flex items-center rounded-md bg-zinc-950 p-0.5 border border-zinc-800 text-xs font-medium self-start sm:self-auto">
          <button
            type="button"
            onClick={() => setFilterMode('all')}
            className={`px-2.5 py-1 rounded-xs transition-colors cursor-pointer font-mono tabular-nums ${
              filterMode === 'all'
                ? 'bg-zinc-800 text-zinc-100'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {t('Tất cả')} ({alerts.length})
          </button>
          <button
            type="button"
            onClick={() => setFilterMode('unresolved')}
            className={`px-2.5 py-1 rounded-xs transition-colors cursor-pointer font-mono tabular-nums ${
              filterMode === 'unresolved'
                ? 'bg-zinc-800 text-zinc-100'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {t('Chưa xử lý')} ({unresolvedCount})
          </button>
          <button
            type="button"
            onClick={() => setFilterMode('resolved')}
            className={`px-2.5 py-1 rounded-xs transition-colors cursor-pointer font-mono tabular-nums ${
              filterMode === 'resolved'
                ? 'bg-zinc-800 text-zinc-100'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {t('Đã xử lý')} ({resolvedCount})
          </button>
        </div>
      </div>

      {/* Nội dung bảng */}
      {filteredAlerts.length === 0 ? (
        <div className="py-10 flex flex-col items-center justify-center text-zinc-500 gap-1.5 border border-dashed border-zinc-800 rounded-md bg-zinc-950/40">
          <CheckCircle className="w-6 h-6 text-zinc-600" />
          <p className="text-xs font-medium text-zinc-400">
            {filterMode === 'unresolved'
              ? t('Không có sự cố nào đang chờ xử lý')
              : t('Chưa có sự cố té ngã nào được ghi nhận')}
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-md border border-zinc-800">
          <table className="w-full text-left text-xs text-zinc-300">
            <thead className="bg-zinc-950 text-zinc-400 font-medium border-b border-zinc-800">
              <tr>
                <th className="py-2.5 px-3.5">{t('Thời gian')}</th>
                <th className="py-2.5 px-3.5">{t('Thiết bị')}</th>
                <th className="py-2.5 px-3.5">{t('Điểm / Ngưỡng')}</th>
                <th className="py-2.5 px-3.5">{t('Mô hình phát hiện')}</th>
                <th className="py-2.5 px-3.5">{t('Ảnh hiện trường')}</th>
                <th className="py-2.5 px-3.5">{t('Trạng thái')}</th>
                <th className="py-2.5 px-3.5 text-right">{t('Thao tác')}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/80 bg-zinc-900/40">
              {filteredAlerts.map((item) => {
                const dateObj = new Date(item.timestamp * 1000);
                const timeStr = dateObj.toLocaleTimeString(locale, {
                  hour: '2-digit',
                  minute: '2-digit',
                  second: '2-digit'
                });
                const dateStr = dateObj.toLocaleDateString(locale, {
                  day: '2-digit',
                  month: '2-digit'
                });
                const resolvedSnap = resolveSnapshotUrl(item.snapshot_url, backendUrl);

                return (
                  <tr key={item.event_id} className="hover:bg-zinc-800/40 transition-colors">
                    <td className="py-2.5 px-3.5 font-mono tabular-nums whitespace-nowrap">
                      <span className="text-zinc-200 font-medium">{timeStr}</span>
                      <span className="text-zinc-500 ml-1.5 text-[11px]">{dateStr}</span>
                    </td>
                    <td className="py-2.5 px-3.5 font-mono text-zinc-300 whitespace-nowrap">
                      {item.device_id}
                    </td>
                    <td className="py-2.5 px-3.5 font-mono tabular-nums whitespace-nowrap">
                      <span className="text-red-400 font-semibold">
                        {item.anomaly_score.toFixed(4)}
                      </span>
                      <span className="text-zinc-500 text-[11px] ml-1">
                        / {item.threshold.toFixed(4)}
                      </span>
                    </td>
                    <td className="py-2.5 px-3.5 font-mono text-zinc-400 whitespace-nowrap">
                      {item.model_used || 'supervised_classifier'}
                    </td>
                    <td className="py-2.5 px-3.5">
                      {resolvedSnap ? (
                        <button
                          type="button"
                          onClick={() => setSelectedAlert(item)}
                          className="group relative w-14 h-10 rounded overflow-hidden border border-zinc-700 hover:border-zinc-400 transition-colors block cursor-pointer bg-black"
                          title={t('Nhấn để phóng to ảnh hiện trường')}
                        >
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={resolvedSnap}
                            alt={t('Ảnh chụp sự cố')}
                            className="object-cover w-full h-full group-hover:opacity-80 transition-opacity"
                          />
                          <span className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 bg-black/40 transition-opacity">
                            <ZoomIn className="w-3.5 h-3.5 text-white" />
                          </span>
                        </button>
                      ) : (
                        <span className="text-zinc-600 text-[11px]">{t('Không có ảnh')}</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3.5 whitespace-nowrap">
                      {item.status === 'FALSE_ALARM' ? (
                        <span className="inline-flex px-2 py-0.5 rounded text-[11px] font-medium bg-amber-950/80 text-amber-300 border border-amber-800">{t('Báo động giả')}</span>
                      ) : item.status === 'CONFIRMED' ? (
                        <span className="inline-flex px-2 py-0.5 rounded text-[11px] font-medium bg-sky-950/80 text-sky-300 border border-sky-800">{t('Ngã thật')}</span>
                      ) : item.acknowledged ? (
                        <span className="inline-flex px-2 py-0.5 rounded text-[11px] font-medium bg-zinc-800 text-zinc-300 border border-zinc-700">{t('Đã xử lý')}</span>
                      ) : (
                        <span className="inline-flex px-2 py-0.5 rounded text-[11px] font-medium bg-red-950/90 text-red-400 border border-red-800">{t('Chưa xử lý')}</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3.5 text-right whitespace-nowrap">
                      {!item.acknowledged ? (
                        <div className="inline-flex gap-1.5">
                          <button type="button" onClick={() => (onSetStatus ? onSetStatus(item.event_id, 'CONFIRMED') : onAcknowledge(item.event_id))} className="px-2.5 py-1 rounded bg-zinc-100 hover:bg-zinc-200 text-zinc-950 text-[11px] font-semibold cursor-pointer">
                            {t('Ngã thật')}
                          </button>
                          {onSetStatus && (
                            <button type="button" onClick={() => onSetStatus(item.event_id, 'FALSE_ALARM')} className="px-2.5 py-1 rounded border border-zinc-600 text-zinc-200 hover:bg-zinc-800 text-[11px] font-semibold cursor-pointer">
                              {t('Báo giả')}
                            </button>
                          )}
                        </div>
                      ) : (
                        <span className="text-[11px] text-zinc-600 font-mono">{t('Hoàn tất')}</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Hộp thoại <dialog> chuẩn HTML5 hiển thị ảnh hiện trường */}
      <dialog
        ref={dialogRef}
        closedby="any"
        aria-labelledby="snapshotDialogTitle"
        className="m-auto bg-zinc-900 text-zinc-100 border border-zinc-700 rounded-lg max-w-2xl w-[calc(100%-2rem)] p-0 shadow-2xl open:flex open:flex-col"
      >
        {selectedAlert && (
          <div className="p-4 flex flex-col gap-3">
            <div className="flex items-center justify-between border-b border-zinc-800 pb-2.5">
              <div>
                <h3 id="snapshotDialogTitle" className="text-sm font-semibold text-zinc-100">
                  {t('Ảnh chụp hiện trường — Thiết bị')} {selectedAlert.device_id}
                </h3>
                <p className="text-xs text-zinc-400 font-mono tabular-nums mt-0.5">
                  {t('Điểm bất thường:')} {selectedAlert.anomaly_score.toFixed(4)} ({t('Ngưỡng:')} {selectedAlert.threshold.toFixed(4)})
                </p>
              </div>
              <button
                type="button"
                onClick={() => dialogRef.current?.close()}
                className="p-1.5 rounded-md hover:bg-zinc-800 text-zinc-400 hover:text-zinc-100 cursor-pointer"
                aria-label={t('Đóng cửa sổ')}
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="relative rounded-md overflow-hidden bg-black flex items-center justify-center min-h-[300px] border border-zinc-800">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={selectedSnapshotUrl}
                alt={t('Ảnh chụp sự cố té ngã')}
                className="max-h-[480px] w-auto object-contain"
                onError={(e) => {
                  (e.target as HTMLImageElement).src =
                    'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="320" height="200" viewBox="0 0 320 200"><rect width="320" height="200" fill="%2318181b"/><text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" fill="%2371717a" font-family="sans-serif" font-size="13">Không thể tải ảnh hiện trường</text></svg>';
                }}
              />
            </div>

            <div className="flex items-center justify-between text-xs text-zinc-400 pt-1">
              <div className="flex items-center gap-3">
                <a
                  href={selectedSnapshotUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-zinc-300 hover:text-zinc-50 underline underline-offset-4"
                >
                  {t('Mở ảnh gốc ở tab mới')}
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>

              {!selectedAlert.acknowledged && (
                <button
                  type="button"
                  onClick={() => {
                    onAcknowledge(selectedAlert.event_id);
                    dialogRef.current?.close();
                  }}
                  className="px-3 py-1.5 rounded bg-zinc-100 hover:bg-zinc-200 text-zinc-950 font-semibold cursor-pointer"
                >
                  {t('Xác nhận đã xử lý')}
                </button>
              )}
            </div>
          </div>
        )}
      </dialog>
    </section>
  );
}

