'use client';

import React from 'react';
import { Sliders, PlayCircle, Sparkles } from 'lucide-react';

interface ModelSwitcherProps {
  activeModelKey: string;
  onSwitchModel: (key: string) => void;
  onTriggerFall: () => void;
  status: 'NORMAL' | 'FALL_DETECTED';
}

const MODELS = [
  {
    key: 'int8_quantized',
    name: 'INT8 Quantized',
    sub: 'ONNX (43 KB) - Nhanh nhất',
    tag: 'Tối ưu Edge'
  },
  {
    key: 'pruned_student',
    name: 'Pruned Student',
    sub: 'PyTorch (129 KB) - Thưa 25%',
    tag: 'Pruned'
  },
  {
    key: 'distilled_student',
    name: 'Distilled Student',
    sub: 'PyTorch (129 KB) - 1D-CNN',
    tag: 'Distilled'
  },
  {
    key: 'teacher_big',
    name: 'Teacher Big Model',
    sub: 'Bi-GRU (1.39 MB) - Gốc',
    tag: 'Teacher'
  }
];

export default function ModelSwitcher({
  activeModelKey,
  onSwitchModel,
  onTriggerFall,
  status
}: ModelSwitcherProps) {
  const isFall = status === 'FALL_DETECTED';

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col gap-4 shadow-lg">
      <div className="flex justify-between items-center border-b border-slate-800/80 pb-2.5">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
          <Sliders className="w-4 h-4 text-cyan-400" />
          <span>Edge Model Switcher (Hot-Swap)</span>
        </div>
        <span className="text-[11px] text-slate-400">Chọn để so sánh hiệu năng trực tiếp</span>
      </div>

      {/* Grid 4 nút chọn model */}
      <div className="grid grid-cols-2 gap-2.5">
        {MODELS.map((m) => {
          const isActive = activeModelKey === m.key;
          return (
            <button
              key={m.key}
              onClick={() => onSwitchModel(m.key)}
              className={`flex flex-col items-start p-3 rounded-xl border text-left transition-all duration-200 ${
                isActive
                  ? 'bg-cyan-500/15 border-cyan-500/60 shadow-[0_0_15px_rgba(6,182,212,0.2)]'
                  : 'bg-slate-950/60 border-slate-800/80 hover:bg-slate-800/60 hover:border-slate-700'
              }`}
            >
              <div className="flex justify-between items-center w-full mb-1">
                <span className={`text-xs font-bold ${isActive ? 'text-cyan-300' : 'text-slate-200'}`}>
                  {m.name}
                </span>
                <span
                  className={`text-[9px] px-1.5 py-0.5 rounded font-mono ${
                    isActive ? 'bg-cyan-500 text-slate-950 font-bold' : 'bg-slate-800 text-slate-400'
                  }`}
                >
                  {m.tag}
                </span>
              </div>
              <span className="text-[10px] text-slate-400 leading-tight">{m.sub}</span>
            </button>
          );
        })}
      </div>

      {/* Nút bấm kích hoạt giả lập té ngã */}
      <button
        onClick={onTriggerFall}
        disabled={isFall}
        className={`w-full py-2.5 px-4 rounded-xl flex items-center justify-center gap-2 font-bold text-xs transition-all duration-200 shadow-md ${
          isFall
            ? 'bg-rose-950/50 border border-rose-800 text-rose-300 cursor-not-allowed'
            : 'bg-rose-600 hover:bg-rose-500 text-white shadow-rose-950/50 hover:shadow-rose-600/30'
        }`}
      >
        {isFall ? (
          <>
            <Sparkles className="w-4 h-4 animate-spin text-rose-300" />
            ĐANG CẢNH BÁO SỰ CỐ TÉ NGÃ...
          </>
        ) : (
          <>
            <PlayCircle className="w-4 h-4" />
            Kích hoạt mô phỏng ngã (Simulate Fall 3s)
          </>
        )}
      </button>
    </div>
  );
}
