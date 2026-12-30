"""Deploy lên Modal (GPU serverless: không có người dùng thì GPU tự tắt).

    modal run modal_app.py::download_models   # chạy 1 lần: tải model về Volume
    modal deploy modal_app.py                  # deploy, Modal in ra link web

Cú pháp Modal có thể đổi theo phiên bản; nếu lỗi, đối chiếu với docs tại modal.com/docs.
"""
import os

import modal

# Đặt biến môi trường lúc deploy để tạo bản thử nghiệm riêng, không đụng demo đang chạy.
# Không đặt gì thì deploy đúng như cũ (T4 + model.generate).
APP_NAME = os.environ.get("APP_NAME", "durian-diagnosis")
GPU = os.environ.get("PIPELINE_GPU", "T4")
LLM_BACKEND = os.environ.get("LLM_BACKEND", "hf")
VLLM_URL = os.environ.get("VLLM_URL", "")
USE_VLLM = LLM_BACKEND == "vllm"
if USE_VLLM and not VLLM_URL:
    raise SystemExit("LLM_BACKEND=vllm thì phải đặt thêm VLLM_URL")
DEPLOY_ENV = {"APP_NAME": APP_NAME, "PIPELINE_GPU": GPU, "LLM_BACKEND": LLM_BACKEND, "VLLM_URL": VLLM_URL}

app = modal.App(APP_NAME)

models_vol = modal.Volume.from_name("durian-models", create_if_missing=True)   # chứa LoRA adapter
cache_vol = modal.Volume.from_name("durian-hf-cache", create_if_missing=True)  # cache model Hugging Face

gpu_base = modal.Image.debian_slim(python_version="3.11").pip_install_from_requirements("requirements.txt")
if USE_VLLM:
    gpu_base = gpu_base.pip_install("openai>=1.76,<3")

gpu_image = (
    gpu_base
    .env({"HF_HOME": "/cache/hf", "ADAPTER_PATH": "/models/qwen2.5-vl-durian-neutral", **DEPLOY_ENV})
    .add_local_dir("data", "/root/data")
    .add_local_python_source("app")
)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]==0.115.*", "python-multipart")
    .env(DEPLOY_ENV)
    .add_local_dir("static", "/root/static")
    .add_local_python_source("app")
)


@app.function(image=gpu_image, volumes={"/cache": cache_vol}, timeout=3600)
def download_models():
    """Tải sẵn 4 model công khai về Volume để các lần khởi động sau không phải tải lại."""
    from huggingface_hub import snapshot_download

    from app import config as C

    for repo in (C.VLM_BASE, C.LLM_NAME, C.EMB_NAME, C.RERANK_NAME):
        print("Tải", repo)
        snapshot_download(repo)
    cache_vol.commit()


@app.cls(
    image=gpu_image,
    gpu=GPU,
    cpu=2.0,                # mặc định Modal cấp rất ít CPU, nạp model sẽ cực chậm
    memory=24576,           # 24 GB RAM: nạp model 7B rồi nén 4-bit cần nhiều RAM
    volumes={"/models": models_vol, "/cache": cache_vol},
    secrets=[modal.Secret.from_name("vllm-key", required_keys=["VLLM_API_KEY"])] if USE_VLLM else [],
    scaledown_window=300 if USE_VLLM else 1800,   # rảnh 5 phút (thử nghiệm) / 30 phút (demo) thì tắt GPU
    timeout=900,
    max_containers=1,       # tối đa 1 GPU chạy cùng lúc, tránh tốn tiền ngoài ý muốn
)
class Pipeline:
    @modal.enter()
    def load(self):
        from app.pipeline import DurianPipeline

        self.p = DurianPipeline()

    @modal.method()
    def warmup(self) -> bool:
        """Gọi khi người dùng vừa mở trang: chỉ để GPU bật và nạp model sẵn."""
        return True

    @modal.method()
    def analyze(self, image_bytes: bytes) -> dict:
        return self.p.analyze(image_bytes)

    @modal.method()
    def report(self, vlm: dict, question: str) -> dict:
        return self.p.report(vlm, question)

    @modal.method()
    def diagnose(self, image_bytes: bytes, question: str) -> dict:
        return self.p.diagnose(image_bytes, question)

    @modal.method()
    def ask(self, vlm: dict, question: str) -> dict:
        return self.p.ask(vlm, question)


@app.function(image=web_image, scaledown_window=1800, timeout=900)   # lần đầu GPU nạp model mất vài phút
@modal.asgi_app()
def web():
    from app.api import create_app

    class RemoteBackend:
        def warmup(self):
            Pipeline().warmup.spawn()   # không chờ, chỉ kích GPU bật

        def analyze(self, image_bytes):
            return Pipeline().analyze.remote(image_bytes)

        def report(self, vlm, question):
            return Pipeline().report.remote(vlm, question)

        def diagnose(self, image_bytes, question):
            return Pipeline().diagnose.remote(image_bytes, question)

        def ask(self, vlm, question):
            return Pipeline().ask.remote(vlm, question)

    return create_app(RemoteBackend())
