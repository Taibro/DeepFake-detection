## 📌 Summary
- **Type**: 🚀 Feature | 🐛 Bugfix | ♻️ Refactor | 🔧 Chore | 📝 Docs | ⚡ Perf | 🧪 Research
- **Module Affected**:
  - [ ] `backend` (FastAPI + PyTorch/ONNX + MediaPipe + Modal)
  - [ ] `frontend` (React 19 + Vite UI)
  - [ ] `train_and_test_model` (Training / Evaluation / Data Prep)
  - [ ] Infrastructure / CI/CD (`.github/workflows`, Modal, Cloudflare Pages)
- **Relates to Issue**: Fixes #

---

## 🛠️ Changes Details
### Backend (`backend`)
- [ ] New / Modified REST or WebSocket Endpoints (`/api/health`, `/api/analyze-video`, `/api/windows`, `/ws/webcam`, `/ws/window`): `...`
- [ ] Model Architecture / Inference Logic (`main.py`, `model_arch.py`, `export_onnx.py`): `...`
- [ ] Modal Serverless Config (`modal_app.py`, Volume `deepfake-weights`): `...`
- [ ] Checked: Desktop/PyTorch imports (`pygetwindow`, `mss`, `torch`, `model_arch`) guarded for Modal ONNX-only runtime
- [ ] Checked: Local `pyproject.toml` and `uv.lock` preserved for Windows Desktop mode

### Frontend (`frontend`)
- [ ] Mode: `Webcam` | `Window Capture` | `Video Upload` | `UI / Layout`
- [ ] Updated Component / Assets (`src/App.jsx`, `public/`): `...`
- [ ] API & WebSocket Integration (`VITE_API_BASE_URL`): `...`

### Model & Research (`train_and_test_model`)
- [ ] Dataset / Training / Evaluation / Cross-Dataset / rPPG Verification: `...`

---

## 🔒 Model Parity, Weights & Deployment Safety
- [ ] **No Large Binaries in Git**: `.pth`, `.onnx`, `.mp4`, `.avi`, `.mov` excluded via `.gitignore`; deployment weights uploaded to Modal Volume `deepfake-weights`
- [ ] **Preprocessing & Calibration Consistency**: Spatial (`224x224`, ImageNet norm), rPPG (`96x96`, `[0, 1]`, `DIFF_EPS = 0.01`), and EER threshold (`T = 0.78`) aligned across PyTorch and ONNX v6
- [ ] **CORS & Secrets Hygiene**: `CORS_ALLOWED_ORIGINS` (`https://deepfake-fe.pages.dev`, `localhost`) and `VITE_API_BASE_URL` verified; no API tokens or credentials committed

---

## 🧪 Testing & CI Verification
- [ ] **Backend CI**: `uvx ruff check .` & `uv run --no-project python -m compileall -q main.py model_arch.py modal_app.py` passed
- [ ] **Inference Runtime Check**: Verified both Local (`INFERENCE_BACKEND=torch`) and Modal ONNX-only (`INFERENCE_BACKEND=onnx`) modes
- [ ] **Frontend CI**: `npm run lint` & `npm run build` passed
- [ ] **Manual Verification**: Verified REST / WebSocket / UI flows on local or deployed (`taibro--deepfake.modal.run` / `deepfake-fe.pages.dev`) environment

---

## 📸 Proof of Work / Screenshots
> Attach screenshots of UI changes, DevTools Network responses, Swagger/API outputs, or CI logs here.
