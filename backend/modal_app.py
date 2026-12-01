import sys

import modal

app = modal.App("deepfake-detection-backend")
weights_volume = modal.Volume.from_name("deepfake-weights", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "libglib2.0-0",
        "libgl1",
    )
    .pip_install(
        "fastapi>=0.110.0",
        "uvicorn[standard]>=0.27.0",
        "opencv-python-headless>=4.9.0",
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
        "python-multipart>=0.0.9",
        "mediapipe==0.10.14",
        "protobuf>=4.25.3,<5",
        "onnxruntime",
    )
    .add_local_dir(
        ".",
        remote_path="/root/backend",
        ignore=[
            ".venv",
            "__pycache__",
            "*.pth",
            "*.onnx",
            ".git",
        ],
    )
)


@app.function(
    image=image,
    gpu=None,
    cpu=2.0,
    memory=2048,
    volumes={"/weights": weights_volume},
    env={
        "WEIGHTS_DIR": "/weights",
        "INFERENCE_BACKEND": "onnx",
        "CORS_ALLOWED_ORIGINS": "https://deepfake-fe.pages.dev,http://localhost:5173",
    },
    scaledown_window=60,
    timeout=300,
)
@modal.concurrent(max_inputs=10)
@modal.asgi_app(label="deepfake")
def fastapi_app():
    sys.path.insert(0, "/root/backend")
    from main import app as web_app

    return web_app
