'use client';

import React from 'react';
import { Activity, Cpu, ShieldAlert, Video } from 'lucide-react';

export default function DashboardShell() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6 flex flex-col gap-6">
      <header className="flex justify-between items-center border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-emerald-500/10 rounded-lg text-emerald-400 border border-emerald-500/20">
            <Activity className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight">Edge AIoT Anomaly Detection</h1>
            <p className="text-xs text-slate-400">Pose-Based Fall Detection System</p>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-2 text-xs bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-full text-slate-300">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
            Edge Engine: Ready
          </span>
        </div>
      </header>

      <main className="grid grid-cols-1 lg:grid-cols-3 gap-6 flex-1">
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col justify-center items-center min-h-[400px]">
          <Video className="w-12 h-12 text-slate-600 mb-2" />
          <p className="text-sm text-slate-400">Live Video Stream Standby (WebSocket /ws/video)</p>
        </div>

        <div className="flex flex-col gap-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center gap-2 mb-3 text-sm font-semibold text-slate-200">
              <Cpu className="w-4 h-4 text-cyan-400" />
              Edge Performance HUD
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="bg-slate-950 p-2.5 rounded border border-slate-800/80">
                <span className="text-slate-500">FPS</span>
                <p className="text-lg font-mono font-bold text-slate-200">--</p>
              </div>
              <div className="bg-slate-950 p-2.5 rounded border border-slate-800/80">
                <span className="text-slate-500">Latency</span>
                <p className="text-lg font-mono font-bold text-slate-200">-- ms</p>
              </div>
            </div>
          </div>

          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center gap-2 mb-3 text-sm font-semibold text-slate-200">
              <ShieldAlert className="w-4 h-4 text-emerald-400" />
              Anomaly Detection Status
            </div>
            <div className="bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 p-3 rounded-lg text-center font-bold text-sm">
              SYSTEM NORMAL
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
