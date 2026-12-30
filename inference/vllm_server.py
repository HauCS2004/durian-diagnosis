"""Chạy Qwen2.5-7B-Instruct bằng vLLM trên Modal.

Tạo khoá 1 lần:  modal secret create vllm-key VLLM_API_KEY=<chuoi-ngau-nhien-dai>
Deploy:          modal deploy inference/vllm_server.py
Tắt hẳn:         modal app stop qwen-vllm
"""
import os
import subprocess
from pathlib import Path

import modal

# Đổi bản nén khi deploy, ví dụ: $env:VLLM_MODEL="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8"
MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8")
PORT = 8000
MINUTES = 60

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env({"VLLM_LOG_STATS_INTERVAL": "1", "PYTHONPATH": "/root", "VLLM_MODEL": MODEL})  # in mức dùng KV cache mỗi giây
    .add_local_file(Path(__file__).parent / "ban_cjk.py", "/root/ban_cjk.py")
)

app = modal.App("qwen-vllm")


@app.server(
    image=image,
    gpu="L4",  # 24 GB VRAM
    port=PORT,
    routing_region="us-east",
    scaledown_window=5 * MINUTES,  # rảnh 5 phút thì tự tắt GPU
    startup_timeout=15 * MINUTES,
    max_containers=1,  # chỉ 1 GPU: khống chế chi phí và để số đo đúng nghĩa
    target_concurrency=100,
    unauthenticated=True,  # mở ở tầng Modal; vLLM kiểm tra VLLM_API_KEY cho /v1
    secrets=[modal.Secret.from_name("vllm-key", required_keys=["VLLM_API_KEY"])],
    volumes={
        "/root/.cache/huggingface": modal.Volume.from_name(
            "huggingface-cache", create_if_missing=True
        ),
        "/root/.cache/vllm": modal.Volume.from_name(
            "vllm-cache", create_if_missing=True
        ),
    },
)
class Server:
    @modal.enter()
    def start(self):
        self.process = subprocess.Popen(
            [
                "vllm", "serve", MODEL,
                "--served-model-name", "qwen",
                "--host", "0.0.0.0",
                "--port", str(PORT),
                "--max-model-len", "8192",
                "--gpu-memory-utilization", "0.9",
                "--max-num-seqs", "32",  # đủ cho ~29 request 8K; giảm bước CUDA graph lúc khởi động
                "--enable-auto-tool-choice",
                "--tool-call-parser", "hermes",
                "--logits-processors", "ban_cjk:BanCJK",
            ]
        )

    @modal.exit()
    def stop(self):
        self.process.terminate()
