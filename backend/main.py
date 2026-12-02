import asyncio
import base64
import binascii
import collections
import concurrent.futures
import json
import os
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Annotated

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

try:
    import torch
except ImportError:
    torch = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import mss
    import pygetwindow as gw

    DESKTOP_CAPTURE_AVAILABLE = True
except ImportError:
    mss = None
    gw = None
    DESKTOP_CAPTURE_AVAILABLE = False

GW_ERRORS = (getattr(gw, "PyGetWindowException", RuntimeError),) if gw is not None else ()
MSS_SCREENSHOT_ERROR = getattr(getattr(mss, "exception", None), "ScreenShotError", RuntimeError)
MSS_ERRORS = (MSS_SCREENSHOT_ERROR,) if mss is not None else ()

app = FastAPI(title="HUIT Deepfake Scanner API", version="2.0")

allowed_origins = os.getenv(
    "CORS_ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_origin_regex=r"^https://([a-z0-9-]+\.)?deepfake-fe\.pages\.dev$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", "."))
CUDA_AVAILABLE = bool(torch is not None and torch.cuda.is_available())
DEVICE = torch.device("cuda" if CUDA_AVAILABLE else "cpu") if torch is not None else "cpu"

_STATE = {
    "model": None,
    "type": None,
    "path": None,
    "loaded": False,
    "onnx_is_v6": False,
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DIFF_EPS = 0.01
CALIBRATED_EER_THRESHOLD = 0.78

MP_FACE = mp.solutions.face_detection
INFERENCE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1)


def _resolve_weight_path(raw_path: str) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return str(candidate)
    return str(WEIGHTS_DIR / candidate)


def _preprocess_swin(pil_img: Image.Image) -> np.ndarray:
    resized = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1).astype(np.float32)


def _preprocess_rgb01(pil_img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    resized = pil_img.resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1).astype(np.float32)


def _try_load_pytorch(pth_path: str) -> bool:
    if torch is None or not Path(pth_path).exists():
        return False
    try:
        from model_arch import build_fusion_model

        model = build_fusion_model()
        ckpt = torch.load(pth_path, map_location=DEVICE, weights_only=False)
        st = ckpt.get("model_state", ckpt)
        model.load_state_dict(st, strict=False)
        model.to(DEVICE)
        model.eval()
        _STATE["model"] = model
        _STATE["type"] = "pytorch"
        _STATE["path"] = pth_path
        _STATE["loaded"] = True
        _STATE["onnx_is_v6"] = False
        print(f"Loaded PyTorch model from {pth_path} on {DEVICE}.")
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as e:
        print(f"Failed to load PyTorch model {pth_path}: {e}")
        return False
    else:
        return True


def _try_load_onnx(onnx_candidates: list[str]) -> bool:
    if ort is None:
        return False
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if CUDA_AVAILABLE
        else ["CPUExecutionProvider"]
    )
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    for onnx_path in onnx_candidates:
        if not onnx_path or not Path(onnx_path).exists():
            continue
        try:
            session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
            _STATE["model"] = session
            _STATE["type"] = "onnx"
            _STATE["path"] = onnx_path
            _STATE["loaded"] = True
            _STATE["onnx_is_v6"] = len(session.get_inputs()) == 3
            print(f"Loaded ONNX model ({'v6' if _STATE['onnx_is_v6'] else 'v5'}) from {onnx_path}.")
        except (OSError, RuntimeError, ValueError, TypeError) as e:
            print(f"Failed to load ONNX model {onnx_path}: {e}")
        else:
            return True
    return False


def get_model():
    if _STATE["model"] is not None:
        return _STATE["model"]

    default_backend = "torch" if torch is not None else "onnx"
    backend_pref = os.getenv("INFERENCE_BACKEND", os.getenv("MODEL_BACKEND", default_backend)).strip().lower()
    pth_path = _resolve_weight_path(os.getenv("PTH_MODEL_PATH", "fusion_model_best.pth"))
    raw_onnx = os.getenv("ONNX_MODEL_PATH", "").strip()
    custom_onnx = _resolve_weight_path(raw_onnx) if raw_onnx else ""
    onnx_candidates = [
        c
        for c in [
            custom_onnx,
            str(WEIGHTS_DIR / "fusion_model_v6_best_int8.onnx"),
            str(WEIGHTS_DIR / "fusion_model_v6_best.onnx"),
            str(WEIGHTS_DIR / "fusion_model_v5_best.onnx"),
        ]
        if c
    ]

    if backend_pref in {"torch", "pytorch"}:
        if _try_load_pytorch(pth_path) or _try_load_onnx(onnx_candidates):
            return _STATE["model"]
    elif backend_pref == "onnx":
        if _try_load_onnx(onnx_candidates) or _try_load_pytorch(pth_path):
            return _STATE["model"]
    elif CUDA_AVAILABLE:
        if _try_load_pytorch(pth_path) or _try_load_onnx(onnx_candidates):
            return _STATE["model"]
    elif _try_load_onnx(onnx_candidates) or _try_load_pytorch(pth_path):
        return _STATE["model"]

    _STATE["loaded"] = False
    _STATE["path"] = None
    print(f"Neither {pth_path} nor {onnx_candidates} could be loaded.")
    return _STATE["model"]


@app.on_event("startup")
async def startup():
    get_model()


def calibrate_probability(raw_prob: float, threshold: float = CALIBRATED_EER_THRESHOLD) -> float:
    if raw_prob < threshold:
        return float(0.5 * (raw_prob / max(1e-5, threshold)))
    return float(0.5 + 0.5 * ((raw_prob - threshold) / max(1e-5, 1.0 - threshold)))


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _prepare_v6_inputs(
    face_crops: list[np.ndarray],
    prev_face_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sp_list, app_list, mot_list = [], [], []
    prev_app = (
        _preprocess_rgb01(Image.fromarray(prev_face_rgb), (96, 96))[None, None, ...]
        if prev_face_rgb is not None
        else None
    )

    for crop in face_crops:
        pil = Image.fromarray(crop)
        sp = _preprocess_swin(pil)[None, None, ...]
        app_arr = _preprocess_rgb01(pil, (96, 96))[None, None, ...]
        if prev_app is not None:
            mot = (app_arr - prev_app) / (app_arr + prev_app + DIFF_EPS)
        else:
            mot = np.zeros_like(app_arr)

        sp_list.append(sp)
        app_list.append(app_arr)
        mot_list.append(mot)
        prev_app = app_arr

    return (
        np.concatenate(sp_list, axis=0).astype(np.float32),
        np.concatenate(app_list, axis=0).astype(np.float32),
        np.concatenate(mot_list, axis=0).astype(np.float32),
    )


def _run_v6_forward(
    model,
    batch_sp: np.ndarray,
    batch_app: np.ndarray,
    batch_mot: np.ndarray,
) -> list[float]:
    if _STATE["type"] == "pytorch" and torch is not None:
        with torch.inference_mode():
            logits = model(
                torch.from_numpy(batch_sp).to(DEVICE),
                torch.from_numpy(batch_app).to(DEVICE),
                torch.from_numpy(batch_mot).to(DEVICE),
            )
            probs = torch.sigmoid(logits).reshape(-1).cpu().tolist()
            return [float(p) for p in probs]

    input_names = [inp.name for inp in model.get_inputs()]
    ort_inputs = {
        input_names[0]: batch_sp,
        input_names[1]: batch_app,
        input_names[2]: batch_mot,
    }
    logits = np.asarray(model.run(None, ort_inputs)[0], dtype=np.float32).reshape(-1)
    return [float(p) for p in _sigmoid_np(logits)]


def infer_face(face_rgb: np.ndarray, prev_face_rgb: np.ndarray | None = None) -> float:
    model = get_model()
    if model is None:
        return 0.5

    if _STATE["type"] == "pytorch" or _STATE["onnx_is_v6"]:
        batch_sp, batch_app, batch_mot = _prepare_v6_inputs([face_rgb], prev_face_rgb)
        raw_prob = _run_v6_forward(model, batch_sp, batch_app, batch_mot)[0]
        return calibrate_probability(raw_prob)

    pil = Image.fromarray(face_rgb)
    vis = _preprocess_swin(pil)[None, ...].astype(np.float32)
    rppg = _preprocess_rgb01(pil, (64, 64))[None, ...].astype(np.float32)
    ort_inputs = {
        model.get_inputs()[0].name: vis,
        model.get_inputs()[1].name: rppg,
    }
    ort_outs = model.run(None, ort_inputs)
    raw_prob = float(ort_outs[0][0][0])
    return calibrate_probability(raw_prob)


def infer_faces_batch(face_crops: list) -> list:
    if not face_crops:
        return []

    model = get_model()
    if model is None:
        return [0.5] * len(face_crops)

    if _STATE["type"] == "pytorch" or _STATE["onnx_is_v6"]:
        batch_sp, batch_app, batch_mot = _prepare_v6_inputs(face_crops)
        raw_probs = _run_v6_forward(model, batch_sp, batch_app, batch_mot)
        return [calibrate_probability(p) for p in raw_probs]

    return [infer_face(crop) for crop in face_crops]


def frame_to_base64(frame_bgr: np.ndarray, quality: int = 75) -> str:
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def detect_and_analyze(
    frame_bgr: np.ndarray,
    face_detection,
    history: collections.deque,
    frame_count: int,
    smoothed_prob: float,
    prev_face_holder: list | None = None,
):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)
    detections = []

    if results.detections:
        ih, iw = frame_bgr.shape[:2]
        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            x, y = int(bb.xmin * iw), int(bb.ymin * ih)
            w, h = int(bb.width * iw), int(bb.height * ih)
            px, py = int(w * 0.15), int(h * 0.2)
            x1, y1 = max(0, x - px), max(0, y - py * 2)
            x2, y2 = min(iw, x + w + px), min(ih, y + h + py)

            face_crop = rgb[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            if frame_count % 3 == 0:
                prev_crop = prev_face_holder[0] if prev_face_holder else None
                raw = infer_face(face_crop, prev_crop)
                if prev_face_holder:
                    prev_face_holder[0] = face_crop
                history.append(raw)
                smoothed_prob = sum(history) / len(history)

            is_fake = smoothed_prob > 0.5
            pct = smoothed_prob * 100 if is_fake else (1 - smoothed_prob) * 100
            label = f"{'DEEPFAKE' if is_fake else 'REAL'}: {pct:.1f}%"
            color = (0, 0, 220) if is_fake else (0, 200, 80)

            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame_bgr, (x1, y1 - 28), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame_bgr,
                label,
                (x1 + 2, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            detections.append(
                {
                    "is_fake": is_fake,
                    "probability": round(smoothed_prob, 4),
                    "confidence": round(pct, 1),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                }
            )

    return frame_bgr, smoothed_prob, len(detections) > 0, detections


def _analyze_stream_frame(
    frame_bgr: np.ndarray,
    face_detection,
    prev_face_crop: np.ndarray | None,
):
    ih, iw = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)
    if not results.detections:
        return None, None, None, iw, ih

    det = results.detections[0]
    bb = det.location_data.relative_bounding_box
    x, y = int(bb.xmin * iw), int(bb.ymin * ih)
    w, h = int(bb.width * iw), int(bb.height * ih)
    px, py = int(w * 0.15), int(h * 0.2)
    x1, y1 = max(0, x - px), max(0, y - py * 2)
    x2, y2 = min(iw, x + w + px), min(ih, y + h + py)

    face_crop = rgb[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None, None, None, iw, ih

    raw_prob = infer_face(face_crop, prev_face_crop)
    bbox = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    return raw_prob, bbox, face_crop, iw, ih


@app.websocket("/ws/analyze-stream")
async def ws_analyze_stream(ws: WebSocket):
    await ws.accept()
    history: collections.deque = collections.deque(maxlen=8)
    smoothed_prob = 0.5
    prev_face_crop = None
    face_det = MP_FACE.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    loop = asyncio.get_running_loop()

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            raw_bytes = msg.get("bytes")
            if raw_bytes is None:
                text_data = msg.get("text")
                if not text_data:
                    continue
                try:
                    payload = json.loads(text_data)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if payload.get("action") == "reset":
                    history.clear()
                    prev_face_crop = None
                    smoothed_prob = 0.5
                    continue
                frame_b64 = payload.get("frame", "")
                if "," in frame_b64:
                    frame_b64 = frame_b64.split(",", 1)[1]
                try:
                    raw_bytes = base64.b64decode(frame_b64)
                except (ValueError, binascii.Error):
                    continue

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            raw_prob, bbox, face_crop, iw, ih = await loop.run_in_executor(
                INFERENCE_EXECUTOR,
                _analyze_stream_frame,
                frame,
                face_det,
                prev_face_crop,
            )

            if raw_prob is None or bbox is None or face_crop is None:
                await ws.send_json(
                    {
                        "face_found": False,
                        "detections": [],
                        "smoothed_prob": round(smoothed_prob, 4),
                        "frame_width": iw,
                        "frame_height": ih,
                    }
                )
                continue

            prev_face_crop = face_crop
            history.append(raw_prob)
            smoothed_prob = sum(history) / len(history)
            is_fake = smoothed_prob > 0.5
            pct = smoothed_prob * 100 if is_fake else (1 - smoothed_prob) * 100

            await ws.send_json(
                {
                    "face_found": True,
                    "detections": [
                        {
                            "is_fake": is_fake,
                            "probability": round(smoothed_prob, 4),
                            "confidence": round(pct, 1),
                            "bbox": bbox,
                        }
                    ],
                    "smoothed_prob": round(smoothed_prob, 4),
                    "frame_width": iw,
                    "frame_height": ih,
                }
            )
    except WebSocketDisconnect:
        pass
    except (RuntimeError, OSError, ValueError, cv2.error) as e:
        print(f"Analyze stream WS error: {e}")
    finally:
        face_det.close()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _STATE["loaded"],
        "model_type": _STATE["type"],
        "model_path": _STATE["path"],
        "device": str(DEVICE),
        "desktop_capture_available": DESKTOP_CAPTURE_AVAILABLE,
    }


def find_target_window(window_id: int | None = None, window_title: str | None = None):
    if not DESKTOP_CAPTURE_AVAILABLE or gw is None:
        return None

    all_wins = gw.getAllWindows()

    if window_id:
        with suppress(ValueError, TypeError):
            target_hwnd = int(window_id)
            for w in all_wins:
                if int(getattr(w, "_hWnd", 0)) == target_hwnd:
                    return w

    if window_title:
        title_str = str(window_title).strip()
        if title_str:
            exact_matches = [
                w
                for w in all_wins
                if getattr(w, "title", "").strip() == title_str
                and ((w.width > 50 and w.height > 50) or w.isMinimized)
            ]
            if exact_matches:
                return max(exact_matches, key=lambda w: (not w.isMinimized, w.width * w.height))

            sub_matches = [
                w
                for w in all_wins
                if title_str.lower() in getattr(w, "title", "").lower()
                and ((w.width > 50 and w.height > 50) or w.isMinimized)
            ]
            if sub_matches:
                return max(sub_matches, key=lambda w: (not w.isMinimized, w.width * w.height))

            rev_matches = [
                w
                for w in all_wins
                if getattr(w, "title", "").strip()
                and getattr(w, "title", "").lower() in title_str.lower()
                and ((w.width > 50 and w.height > 50) or w.isMinimized)
            ]
            if rev_matches:
                return max(rev_matches, key=lambda w: (not w.isMinimized, w.width * w.height))

    return None


@app.get("/api/windows")
def list_windows():
    if not DESKTOP_CAPTURE_AVAILABLE or gw is None:
        msg = "Tính năng quét cửa sổ chỉ hỗ trợ khi chạy local trên Desktop"
        return {
            "windows": [{"id": 0, "title": msg, "width": 0, "height": 0, "is_minimized": False}],
            "titles": [msg],
        }

    forbidden = {
        "HUIT Deepfake Scanner",
        "Hệ thống Giám định Deepfake",
        "Program Manager",
        "Settings",
        "Taskbar",
        "Microsoft Text Input Application",
        "Default IME",
        "MSCTFIME UI",
        "Windows Input Experience",
        "frontend",
    }
    wins = []
    seen_hwnds = set()

    try:
        for w in gw.getAllWindows():
            raw_hwnd = getattr(w, "_hWnd", None)
            if raw_hwnd is None:
                continue
            hwnd = int(raw_hwnd)
            if hwnd in seen_hwnds:
                continue
            seen_hwnds.add(hwnd)

            title = w.title.strip() if (w.title and hasattr(w, "title")) else ""
            if not title:
                continue

            if any(f.lower() in title.lower() for f in forbidden if f):
                continue

            if (w.width > 80 and w.height > 80) or w.isMinimized:
                wins.append(
                    {
                        "id": hwnd,
                        "title": title,
                        "width": int(w.width),
                        "height": int(w.height),
                        "is_minimized": bool(w.isMinimized),
                    }
                )
    except (AttributeError, TypeError, ValueError, *GW_ERRORS) as e:
        print(f"Lỗi khi quét cửa sổ: {e}")

    if not wins:
        wins = [
            {
                "id": 0,
                "title": "Không tìm thấy cửa sổ (Hãy mở VLC, Chrome hoặc video)",
                "width": 0,
                "height": 0,
                "is_minimized": False,
            }
        ]

    return {
        "windows": wins,
        "titles": [w["title"] for w in wins],
    }


@app.post("/api/windows/activate")
async def activate_window(req: Request):
    if not DESKTOP_CAPTURE_AVAILABLE or gw is None:
        return {"status": "unavailable", "message": "Desktop capture is unavailable in server mode."}

    try:
        data = await req.json()
        target_id = data.get("window_id")
        target_title = data.get("window_title")
        win = find_target_window(target_id, target_title)
        if win:
            if win.isMinimized:
                with suppress(AttributeError, RuntimeError, OSError, *GW_ERRORS):
                    win.restore()
            with suppress(AttributeError, RuntimeError, OSError, *GW_ERRORS):
                win.activate()
            return {"status": "ok", "title": getattr(win, "title", "")}
    except (json.JSONDecodeError, ValueError, TypeError, KeyError, *GW_ERRORS) as e:
        return {"status": "error", "message": str(e)}
    else:
        return {"status": "not_found"}


@app.post("/api/analyze-video")
async def analyze_video(file: Annotated[UploadFile, File()]):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    target_samples = 12
    step = max(1, total_frames // target_samples)

    face_det = MP_FACE.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    sampled_items = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % step != 0 or len(sampled_items) >= target_samples:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_det.process(rgb)
        if res.detections:
            ih, iw = frame.shape[:2]
            det = res.detections[0]
            bb = det.location_data.relative_bounding_box
            x, y = int(bb.xmin * iw), int(bb.ymin * ih)
            w, h = int(bb.width * iw), int(bb.height * ih)
            px, py = int(w * 0.15), int(h * 0.2)
            x1, y1 = max(0, x - px), max(0, y - py * 2)
            x2, y2 = min(iw, x + w + px), min(ih, y + h + py)

            crop = rgb[y1:y2, x1:x2]
            if crop.size > 0:
                sampled_items.append(
                    {
                        "frame_idx": frame_count,
                        "crop": crop,
                        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    }
                )

    cap.release()
    with suppress(OSError):
        Path(tmp_path).unlink()
    face_det.close()

    if not sampled_items:
        return JSONResponse({"error": "Không tìm thấy khuôn mặt nào trong video tải lên."}, status_code=422)

    face_crops = [item["crop"] for item in sampled_items]
    probs = infer_faces_batch(face_crops)

    frame_results = []
    for item, prob in zip(sampled_items, probs):
        is_fake = prob > 0.5
        pct = prob * 100 if is_fake else (1 - prob) * 100
        frame_results.append(
            {
                "frame": item["frame_idx"],
                "time_sec": round(item["frame_idx"] / fps, 2),
                "detections": [
                    {
                        "is_fake": is_fake,
                        "probability": round(prob, 4),
                        "confidence": round(pct, 1),
                        "bbox": item["bbox"],
                    }
                ],
            }
        )

    avg_prob = sum(probs) / len(probs) if probs else 0.5
    verdict = "DEEPFAKE" if avg_prob > 0.5 else "REAL"

    return {
        "verdict": verdict,
        "average_probability": round(avg_prob, 4),
        "confidence": round((avg_prob if verdict == "DEEPFAKE" else 1 - avg_prob) * 100, 1),
        "total_video_frames": total_frames,
        "total_frames_analyzed": len(frame_results),
        "frames": frame_results,
    }


@app.websocket("/ws/webcam")
async def ws_webcam(ws: WebSocket, camera_index: int = 0):
    await ws.accept()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened() and camera_index != 0:
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        await ws.send_json({"error": "Cannot open webcam"})
        await ws.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    history: collections.deque = collections.deque(maxlen=8)
    smoothed_prob = 0.5
    face_det = MP_FACE.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    prev_face_crop = None
    current_task = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            if current_task is not None and current_task.done():
                try:
                    raw = current_task.result()
                    history.append(raw)
                    smoothed_prob = sum(history) / len(history)
                except (RuntimeError, ValueError, OSError, cv2.error) as ex:
                    print(f"Async infer error: {ex}")
                current_task = None

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_det.process(rgb)
            detections = []
            face_found = False

            if results.detections:
                face_found = True
                ih, iw = frame.shape[:2]
                for det in results.detections:
                    bb = det.location_data.relative_bounding_box
                    x, y = int(bb.xmin * iw), int(bb.ymin * ih)
                    w, h = int(bb.width * iw), int(bb.height * ih)
                    px, py = int(w * 0.15), int(h * 0.2)
                    x1, y1 = max(0, x - px), max(0, y - py * 2)
                    x2, y2 = min(iw, x + w + px), min(ih, y + h + py)

                    face_crop = rgb[y1:y2, x1:x2]
                    if face_crop.size > 0 and current_task is None:
                        current_task = INFERENCE_EXECUTOR.submit(
                            infer_face,
                            face_crop.copy(),
                            prev_face_crop.copy() if prev_face_crop is not None else None,
                        )
                        prev_face_crop = face_crop

                    is_fake = smoothed_prob > 0.5
                    pct = smoothed_prob * 100 if is_fake else (1 - smoothed_prob) * 100
                    label = f"{'DEEPFAKE' if is_fake else 'REAL'}: {pct:.1f}%"
                    color = (0, 0, 220) if is_fake else (0, 200, 80)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                    cv2.rectangle(frame, (x1, y1 - 28), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(
                        frame,
                        label,
                        (x1 + 2, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )

                    detections.append(
                        {
                            "is_fake": is_fake,
                            "probability": round(smoothed_prob, 4),
                            "confidence": round(pct, 1),
                            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        }
                    )
                    break

            b64 = frame_to_base64(frame, quality=60)
            await ws.send_json(
                {
                    "frame": b64,
                    "face_found": face_found,
                    "detections": detections,
                    "smoothed_prob": round(smoothed_prob, 4),
                }
            )
            await asyncio.sleep(0.01)

    except WebSocketDisconnect:
        pass
    except (RuntimeError, OSError, ValueError, cv2.error) as e:
        print(f"Webcam WS error: {e}")
    finally:
        if current_task is not None and not current_task.done():
            current_task.cancel()
        cap.release()
        face_det.close()


@app.websocket("/ws/window")
async def ws_window(ws: WebSocket):
    await ws.accept()
    if not DESKTOP_CAPTURE_AVAILABLE or mss is None or gw is None:
        await ws.send_json({"error": "Tính năng quét cửa sổ chỉ khả dụng khi chạy local trên Desktop."})
        await ws.close()
        return

    init_data = await ws.receive_json()

    current_target = {
        "id": init_data.get("window_id"),
        "title": init_data.get("window_title", ""),
    }

    sct = mss.mss()
    history: collections.deque = collections.deque(maxlen=8)
    smoothed_prob = 0.5
    face_det = MP_FACE.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    prev_face_crop = None
    current_task = None
    stop_event = asyncio.Event()

    async def command_listener():
        try:
            while not stop_event.is_set():
                msg_text = await ws.receive_text()
                try:
                    data = json.loads(msg_text)
                    if "window_id" in data or "window_title" in data:
                        nonlocal prev_face_crop
                        current_target["id"] = data.get("window_id")
                        current_target["title"] = data.get("window_title", "")
                        prev_face_crop = None
                        history.clear()
                        print(f"Switched capture target to: {current_target}")
                except (json.JSONDecodeError, TypeError, ValueError) as ex:
                    print(f"Parse WS message error: {ex}")
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except (RuntimeError, OSError) as e:
            print(f"Command listener error: {e}")

    listener_task = asyncio.create_task(command_listener())

    try:
        while not stop_event.is_set():
            target_id = current_target.get("id")
            target_title = current_target.get("title")

            win = find_target_window(target_id, target_title)
            if not win:
                await ws.send_json(
                    {
                        "warning": f"Đang chờ cửa sổ '{target_title or target_id}' hiển thị...",
                        "face_found": False,
                        "detections": [],
                    }
                )
                await asyncio.sleep(0.3)
                continue

            if win.isMinimized:
                with suppress(AttributeError, RuntimeError, OSError, *GW_ERRORS):
                    win.restore()
                    await asyncio.sleep(0.12)

            try:
                virt = sct.monitors[0]
                left = max(virt["left"], min(int(win.left), virt["left"] + virt["width"] - 60))
                top = max(virt["top"], min(int(win.top), virt["top"] + virt["height"] - 60))
                width = min(max(60, int(win.width)), virt["left"] + virt["width"] - left)
                height = min(max(60, int(win.height)), virt["top"] + virt["height"] - top)

                monitor = {
                    "top": top,
                    "left": left,
                    "width": width,
                    "height": height,
                }
                sct_img = sct.grab(monitor)
                frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)
                if frame.shape[1] > 960:
                    scale = 960.0 / frame.shape[1]
                    frame = cv2.resize(frame, (960, int(frame.shape[0] * scale)))
            except (RuntimeError, OSError, ValueError, TypeError, cv2.error, *MSS_ERRORS, *GW_ERRORS) as e:
                print(f"Window grab error: {e}")
                await ws.send_json({"warning": f"Lỗi đọc khung hình: {e!s}"})
                await asyncio.sleep(0.2)
                continue

            if current_task is not None and current_task.done():
                try:
                    raw = current_task.result()
                    history.append(raw)
                    smoothed_prob = sum(history) / len(history)
                except (RuntimeError, ValueError, OSError, cv2.error) as ex:
                    print(f"Async infer error: {ex}")
                current_task = None

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_det.process(rgb)
            detections = []
            face_found = False

            if results.detections:
                face_found = True
                ih, iw = frame.shape[:2]
                for det in results.detections:
                    bb = det.location_data.relative_bounding_box
                    x, y = int(bb.xmin * iw), int(bb.ymin * ih)
                    w, h = int(bb.width * iw), int(bb.height * ih)
                    px, py = int(w * 0.15), int(h * 0.2)
                    x1, y1 = max(0, x - px), max(0, y - py * 2)
                    x2, y2 = min(iw, x + w + px), min(ih, y + h + py)

                    face_crop = rgb[y1:y2, x1:x2]
                    if face_crop.size > 0 and current_task is None:
                        current_task = INFERENCE_EXECUTOR.submit(
                            infer_face,
                            face_crop.copy(),
                            prev_face_crop.copy() if prev_face_crop is not None else None,
                        )
                        prev_face_crop = face_crop

                    is_fake = smoothed_prob > 0.5
                    pct = smoothed_prob * 100 if is_fake else (1 - smoothed_prob) * 100
                    label = f"{'DEEPFAKE' if is_fake else 'REAL'}: {pct:.1f}%"
                    color = (0, 0, 220) if is_fake else (0, 200, 80)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                    cv2.rectangle(frame, (x1, y1 - 28), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(
                        frame,
                        label,
                        (x1 + 2, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )

                    detections.append(
                        {
                            "is_fake": is_fake,
                            "probability": round(smoothed_prob, 4),
                            "confidence": round(pct, 1),
                            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        }
                    )
                    break

            b64 = frame_to_base64(frame, quality=55)
            await ws.send_json(
                {
                    "frame": b64,
                    "face_found": face_found,
                    "detections": detections,
                    "smoothed_prob": round(smoothed_prob, 4),
                }
            )
            await asyncio.sleep(0.02)

    except WebSocketDisconnect:
        pass
    except (RuntimeError, OSError, ValueError, cv2.error, *MSS_ERRORS, *GW_ERRORS) as e:
        print(f"Window WS error: {e}")
    finally:
        stop_event.set()
        listener_task.cancel()
        if current_task is not None and not current_task.done():
            current_task.cancel()
        face_det.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
