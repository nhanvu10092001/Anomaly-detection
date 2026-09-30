# Phase 1: Environment Setup & Project Scaffolding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Khởi tạo cấu trúc thư mục hoàn chỉnh, môi trường ảo Python 3.12 với đầy đủ dependencies AI/Edge (PyTorch, Ultralytics, OpenCV, FastAPI, ONNX Runtime) và dự án Frontend Next.js 14+ (App Router, TailwindCSS, Lucide).

**Architecture:** Tạo cấu trúc dự án hai nhánh độc lập `backend/` và `frontend/`. Backend sử dụng FastAPI với Python 3.12 (quản lý qua `uv`), tích hợp sẵn health check endpoint và mô phỏng pipeline inference. Frontend sử dụng Next.js với App Router, Tailwind CSS, Lucide React icons, và Canvas API sẵn sàng nhận stream video.

**Tech Stack:** Python 3.12, uv/pip, FastAPI, Uvicorn, PyTorch, Ultralytics, OpenCV, ONNX Runtime, Next.js 14/15, TypeScript, TailwindCSS, Lucide React.

**Spec:** `docs/superpowers/specs/2026-09-30-fall-detection-edge-aiot-design.md`

## Global Constraints

- Backend phải chạy trên Python 3.12 (tương thích hoàn toàn với PyTorch, torchvision, ultralytics và onnxruntime).
- Cấu trúc thư mục phải tuân thủ nghiêm ngặt quy định trong `CLAUDE.md`.
- FastAPI backend phải có cấu hình CORS mở cho Next.js (`http://localhost:3000`).
- Frontend Next.js sử dụng App Router, TypeScript, TailwindCSS, không sử dụng `pages/` directory cũ.

---

### Task 1: Scaffolding Directory Structure & Configuration Files

**Files:**
- Create: `backend/app/__init__.py`
- Create: `backend/app/api/__init__.py`
- Create: `backend/app/core/__init__.py`
- Create: `backend/app/core/config.py`
- Create: `backend/app/engine/__init__.py`
- Create: `backend/data/.gitkeep`
- Create: `backend/models/__init__.py`
- Create: `backend/models/architectures/__init__.py`
- Create: `backend/models/compression/__init__.py`
- Create: `backend/tests/__init__.py`
- Create: `backend/tests/test_config.py`

**Interfaces:**
- Consumes: None
- Produces: `Settings` object in `backend.app.core.config` containing `PROJECT_NAME`, `API_V1_STR`, `WS_VIDEO_PATH`, `WS_TELEMETRY_PATH`.

- [ ] **Step 1: Write the failing test for configuration**

File: `backend/tests/test_config.py`
```python
from backend.app.core.config import settings

def test_settings_initialization():
    assert settings.PROJECT_NAME == "Edge AIoT Fall Detection System"
    assert settings.API_V1_STR == "/api/v1"
    assert settings.WS_VIDEO_PATH == "/ws/video"
    assert settings.WS_TELEMETRY_PATH == "/ws/telemetry"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest backend/tests/test_config.py` (hoặc kiểm tra file chưa tồn tại)
Expected: FAIL / ModuleNotFoundError

- [ ] **Step 3: Create directory structure and minimal config implementation**

File: `backend/app/core/config.py`
```python
from pydantic import BaseModel

class Settings(BaseModel):
    PROJECT_NAME: str = "Edge AIoT Fall Detection System"
    API_V1_STR: str = "/api/v1"
    WS_VIDEO_PATH: str = "/ws/video"
    WS_TELEMETRY_PATH: str = "/ws/telemetry"
    SLIDING_WINDOW_SIZE: int = 30
    NUM_KEYPOINTS: int = 17
    ANOMALY_THRESHOLD: float = 0.035
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

settings = Settings()
```

- [ ] **Step 4: Create package `__init__.py` files across backend subdirectories**

Ensure all packages under `backend/` have `__init__.py`.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest backend/tests/test_config.py`
Expected: PASS

---

### Task 2: Python Dependencies & Virtual Environment Setup

**Files:**
- Create: `backend/requirements.txt`
- Create: `backend/pyproject.toml`
- Create: `backend/app/main.py`
- Create: `backend/tests/test_main.py`

**Interfaces:**
- Consumes: `backend.app.core.config.settings`
- Produces: FastAPI ASGI application in `backend.app.main:app` with `/health` and `/api/v1/info` endpoints.

- [ ] **Step 1: Create requirements.txt and pyproject.toml**

File: `backend/requirements.txt`
```text
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
pydantic>=2.7.0
numpy>=1.26.0,<2.0.0
opencv-python-headless>=4.9.0
torch>=2.2.0
torchvision>=0.17.0
ultralytics>=8.2.0
onnx>=1.16.0
onnxruntime>=1.18.0
scipy>=1.12.0
scikit-learn>=1.4.0
pytest>=8.0.0
httpx>=0.27.0
websockets>=12.0
```

- [ ] **Step 2: Initialize Python 3.12 Virtual Environment using uv**

Commands:
```bash
/home/si/.local/bin/uv venv backend/.venv --python 3.12
/home/si/.local/bin/uv pip install --python backend/.venv/bin/python -r backend/requirements.txt
```

- [ ] **Step 3: Write the test for FastAPI application**

File: `backend/tests/test_main.py`
```python
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data

def test_system_info():
    response = client.get("/api/v1/info")
    assert response.status_code == 200
    data = response.json()
    assert data["project"] == "Edge AIoT Fall Detection System"
```

- [ ] **Step 4: Implement minimal FastAPI application in `backend/app/main.py`**

File: `backend/app/main.py`
```python
import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": time.time()
    }

@app.get(f"{settings.API_V1_STR}/info")
def system_info():
    return {
        "project": settings.PROJECT_NAME,
        "sliding_window": settings.SLIDING_WINDOW_SIZE,
        "keypoints": settings.NUM_KEYPOINTS,
        "default_threshold": settings.ANOMALY_THRESHOLD
    }
```

- [ ] **Step 5: Run tests to verify backend passes**

Command:
```bash
backend/.venv/bin/pytest backend/tests -v
```
Expected: All tests PASS (test_config.py and test_main.py).

---

### Task 3: Next.js Frontend Scaffolding with Tailwind & Dashboard Shell

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/tailwind.config.ts`
- Create: `frontend/postcss.config.mjs`
- Create: `frontend/app/globals.css`
- Create: `frontend/app/layout.tsx`
- Create: `frontend/app/page.tsx`
- Create: `frontend/components/DashboardShell.tsx`
- Test: Build check (`npm run build`) in `frontend/`

**Interfaces:**
- Consumes: Backend URLs (`http://localhost:8000`, `ws://localhost:8000`)
- Produces: Responsive Industrial Dark-themed AIoT Dashboard landing page.

- [ ] **Step 1: Initialize Next.js project in `frontend/`**

Run create-next-app or scaffold Next.js 14+ structure with TypeScript, TailwindCSS, Lucide-react:
```bash
npx create-next-app@latest frontend --typescript --tailwind --eslint --app --src-dir=false --import-alias="@/*" --use-npm --yes
```

- [ ] **Step 2: Install UI dependencies (lucide-react, clsx, tailwind-merge)**

```bash
cd frontend && npm install lucide-react clsx tailwind-merge
```

- [ ] **Step 3: Implement DashboardShell component with AIoT Edge styling**

File: `frontend/components/DashboardShell.tsx`
```tsx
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
```

- [ ] **Step 4: Update `frontend/app/page.tsx` to render DashboardShell**

File: `frontend/app/page.tsx`
```tsx
import DashboardShell from '@/components/DashboardShell';

export default function Home() {
  return <DashboardShell />;
}
```

- [ ] **Step 5: Verify Frontend build passes**

Run:
```bash
cd frontend && npm run build
```
Expected: Successful production build without TypeScript or Tailwind errors.
