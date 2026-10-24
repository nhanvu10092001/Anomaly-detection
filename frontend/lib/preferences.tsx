'use client';

import React, { createContext, useContext, useEffect, useState, useCallback, useMemo } from 'react';

export type Lang = 'vi' | 'en';
export type Theme = 'dark' | 'light';

const EN_DICT: Record<string, string> = {
  'Hiệu năng': 'Performance',
  'Chưa có dữ liệu hiệu năng: thiết bị biên đang ngoại tuyến.': 'No performance data: the edge device is offline.',
  'Độ trễ (Latency) / khung hình': 'Latency / frame',
  'ngân sách': 'budget',
  'Thông lượng (Throughput)': 'Throughput',
  'trung bình': 'average',
  'thấp nhất': 'lowest',
  'lượt suy luận Stage 2/giây': 'Stage 2 inferences/s',
  'Bộ nhớ RAM (tiến trình Edge)': 'RAM (Edge process)',
  'của mục tiêu': 'of the target',
  'hệ thống': 'system',
  'Edge chưa gửi ram_mb — cần cập nhật pipeline.py': 'Edge is not sending ram_mb — update pipeline.py',
  'Chi phí tính toán (FLOPs)': 'Compute cost (FLOPs)',
  'Chưa đo — chạy ml_pipeline/measure_model_stats.py': 'Not measured — run ml_pipeline/measure_model_stats.py',
  'Độ trễ theo từng tầng (60 mẫu gần nhất)': 'Latency per stage (last 60 samples)',
  'TB': 'avg',
  'Thông lượng theo thời gian (FPS)': 'Throughput over time (FPS)',
  'RAM theo thời gian (MB)': 'RAM over time (MB)',
  'Chi phí từng mô hình (đo offline từ file ONNX)': 'Cost per model (measured offline from ONNX files)',
  'Mô hình': 'Model',
  'Kích thước': 'Size',
  'Tham số': 'Parameters',
  'Điểm thô:': 'Raw score:',
  'hệ số tư thế': 'posture factor',
  'Chống nhiễu:': 'Debounce:',
  'cần': 'need',
  'Ngưỡng': 'Threshold',
  'Trung tâm giám sát té ngã': 'Fall Detection Monitoring Center',
  'Đang đồng bộ thiết bị biên…': 'Syncing with edge device…',
  'chờ xử lý': 'pending',
  'Edge trực tuyến': 'Edge Online',
  'Edge ngoại tuyến': 'Edge Offline',
  'Điều hướng chính': 'Main navigation',
  'Giám sát trực tiếp': 'Live Monitoring',
  'Sự cố': 'Incidents',
  'Phân tích': 'Analytics',
  'Hệ thống': 'System',
  'Backend đã kết nối nhưng thiết bị biên không gửi dữ liệu. Kiểm tra Edge Agent và camera — hệ thống đang KHÔNG giám sát.':
    'Backend is connected, but the Edge device is not sending telemetry. Check Edge Agent and camera — monitoring is INACTIVE.',
  'CẢNH BÁO SỰ CỐ: PHÁT HIỆN NGƯỜI TÉ NGÃ TRONG VÙNG GIÁM SÁT':
    'INCIDENT ALERT: FALL DETECTED IN MONITORED AREA',
  'Điểm bất thường:': 'Anomaly Score:',
  'Ngưỡng kích hoạt:': 'Trigger Threshold:',
  'Đã tắt còi': 'Siren Muted',
  'Tắt tiếng còi': 'Mute Siren',
  'Đã ghi nhận xử lý': 'Acknowledged',
  'Xác nhận & Báo trực ca': 'Confirm & Notify On-Call',
  'Chưa xử lý': 'Unresolved',
  'chưa xử lý': 'unresolved',
  'Ngã thật': 'Confirmed Fall',
  'Báo động giả': 'False Alarm',
  'báo động giả': 'false alarms',
  'Báo giả': 'False Alarm',
  'Đã xử lý': 'Resolved',
  'không rõ': 'unknown',
  'Tổng số sự cố': 'Total Incidents',
  'Trong danh sách đã tải (tối đa 100)': 'In loaded history (up to 100)',
  '24 giờ qua': 'Last 24 Hours',
  'Độ chính xác cảnh báo': 'Alert Precision',
  'Cần phân loại sự cố (Ngã thật / Báo giả)': 'Classify incidents (Confirmed / False Alarm)',
  'Sự cố theo giờ (24 giờ gần nhất)': 'Incidents by Hour (Last 24h)',
  'Biểu đồ cột số sự cố theo giờ': 'Hourly incident bar chart',
  'sự cố': 'incidents',
  'Theo trạng thái xử lý': 'By Resolution Status',
  'Theo mô hình phát hiện': 'By Detection Model',
  'Chưa có dữ liệu.': 'No data available.',
  'Nhật ký sự cố té ngã': 'Fall Incident Logs',
  'Danh sách các sự kiện vượt ngưỡng bất thường được ghi nhận kèm ảnh hiện trường':
    'Recorded anomaly threshold events with scene snapshots',
  'Tất cả': 'All',
  'Không có sự cố nào đang chờ xử lý': 'No pending incidents',
  'Chưa có sự cố té ngã nào được ghi nhận': 'No fall incidents recorded yet',
  'Thời gian': 'Time',
  'Thiết bị': 'Device',
  'Điểm / Ngưỡng': 'Score / Threshold',
  'Mô hình phát hiện': 'Detection Model',
  'Ảnh hiện trường': 'Snapshot',
  'Trạng thái': 'Status',
  'Thao tác': 'Action',
  'Nhấn để phóng to ảnh hiện trường': 'Click to enlarge snapshot',
  'Ảnh chụp sự cố': 'Incident snapshot',
  'Không có ảnh': 'No image',
  'Hoàn tất': 'Done',
  'Ảnh chụp hiện trường — Thiết bị': 'Scene Snapshot — Device',
  'Ngưỡng:': 'Threshold:',
  'Đóng cửa sổ': 'Close dialog',
  'Ảnh chụp sự cố té ngã': 'Fall incident snapshot',
  'Mở ảnh gốc ở tab mới': 'Open original in new tab',
  'Xác nhận đã xử lý': 'Acknowledge',
  'Hiệu năng xử lý tại biên': 'Edge Processing Performance',
  'Tốc độ xử lý': 'Inference Rate',
  'Tổng độ trễ / frame': 'Total Latency / Frame',
  'Chọn để chuyển đổi trực tiếp mô hình trên thiết bị biên':
    'Select to hot-swap active model on the edge device',
  'Đang nạp...': 'Loading...',
  'Kích thước:': 'Size:',
  'Đang dùng': 'Active',
  'Chọn': 'Select',
  'Đối tượng đang theo dõi': 'Tracked Persons',
  'người': 'persons',
  'Không phát hiện người trong khung hình (Stage 0 đang tạm ngưng Pose).':
    'No person in frame (Stage 0 gating Pose detector).',
  'Chưa có đối tượng nào được ghi nhận trong khung hình.':
    'No tracked subjects currently in frame.',
  'Đối tượng': 'Track',
  'PHÁT HIỆN NGÃ': 'FALL DETECTED',
  'NGÃ': 'FALL',
  'Bình thường': 'Normal',
  'Cửa sổ đệm:': 'Sliding Buffer:',
  'mẫu': 'samples',
  'Chế độ sáng': 'Light mode',
  'Chế độ tối': 'Dark mode',
  'Ngôn ngữ': 'Language',
  'Hoạt động': 'Healthy',
  'Đang kiểm tra': 'Checking',
  'Mất kết nối': 'Disconnected',
  'Chuỗi kết nối end-to-end': 'End-to-End Connectivity',
  'Thiết bị biên (Edge Agent)': 'Edge Device (Edge Agent)',
  'Không có telemetry > 3s': 'No telemetry > 3s',
  'Pipeline AI trên thiết bị biên': 'Edge AI Pipeline Latency',
  'Mô hình hiện tại:': 'Active model:',
  'chưa đồng bộ': 'not synced',
  'Công cụ vận hành': 'Operations Console Links',
  'Biểu đồ điểm bất thường': 'Anomaly Score Timeline',
  'Cửa sổ 50 mẫu gần nhất (~5 giây @ 10Hz)': 'Last 50 samples (~5 seconds @ 10Hz)',
  'Hiện tại:': 'Current:',
  'Hiện tại': 'Now',
  'CHỜ TÍN HIỆU CAMERA': 'WAITING FOR CAMERA',
  'Chế độ chờ (Không có người)': 'Standby (Empty Room)',
  'Cỡ khung video': 'Video frame size',
  'Ẩn/hiện khung xương và khung bám sát đối tượng': 'Toggle skeleton and bounding box overlay',
  'Khung xương': 'Skeleton',
  'Luồng camera trực tiếp': 'Live camera stream',
  'Đang kết nối luồng video từ thiết bị biên...': 'Connecting to video stream from edge device...',
  'Đang chờ kết nối luồng video từ thiết bị biên...': 'Waiting for video stream from edge device...',
  'Thiết bị biên chưa nhận được tín hiệu từ camera vật lý (/dev/video0)':
    'Edge device has not received signal from physical camera (/dev/video0)',
  'Kết nối lại': 'Reconnect',
  'Đang chờ tín hiệu camera...': 'Waiting for camera signal...',
  'Số người trong vùng ngắm:': 'Persons in view:',
  'Xác suất có người (Stage 0):': 'Person presence (Stage 0):',
  'Tốc độ luồng:': 'Stream FPS:'
};

interface PreferencesContextValue {
  lang: Lang;
  setLang: (l: Lang) => void;
  locale: string;
  theme: Theme;
  toggleTheme: () => void;
  t: (text: string) => string;
}

const PreferencesContext = createContext<PreferencesContextValue>({
  lang: 'vi',
  setLang: () => {},
  locale: 'vi-VN',
  theme: 'dark',
  toggleTheme: () => {},
  t: (s) => s
});

export function PreferencesProvider({ children }: { children: React.ReactNode }) {
  const [lang, setLangState] = useState<Lang>('vi');
  const [theme, setThemeState] = useState<Theme>('dark');

  useEffect(() => {
    try {
      const savedLang = window.localStorage.getItem('aiot.lang');
      if (savedLang === 'vi' || savedLang === 'en') setLangState(savedLang);
      const savedTheme = window.localStorage.getItem('aiot.theme');
      if (savedTheme === 'dark' || savedTheme === 'light') {
        setThemeState(savedTheme);
        document.documentElement.classList.toggle('light', savedTheme === 'light');
        document.documentElement.classList.toggle('dark', savedTheme === 'dark');
      }
    } catch {
      /* ignore */
    }
  }, []);

  const setLang = useCallback((l: Lang) => {
    setLangState(l);
    try {
      window.localStorage.setItem('aiot.lang', l);
      document.documentElement.lang = l;
    } catch {
      /* ignore */
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => {
      const next: Theme = prev === 'dark' ? 'light' : 'dark';
      try {
        window.localStorage.setItem('aiot.theme', next);
        document.documentElement.classList.toggle('light', next === 'light');
        document.documentElement.classList.toggle('dark', next === 'dark');
      } catch {
        /* ignore */
      }
      return next;
    });
  }, []);

  const t = useCallback(
    (text: string): string => {
      if (lang === 'en') {
        return EN_DICT[text] ?? text;
      }
      return text;
    },
    [lang]
  );

  const locale = lang === 'en' ? 'en-US' : 'vi-VN';

  const value = useMemo(
    () => ({ lang, setLang, locale, theme, toggleTheme, t }),
    [lang, setLang, locale, theme, toggleTheme, t]
  );

  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>;
}

export function useI18n() {
  return useContext(PreferencesContext);
}
