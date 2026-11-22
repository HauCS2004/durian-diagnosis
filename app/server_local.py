"""Chạy toàn bộ trong một tiến trình (Kaggle 2 x T4 hoặc máy có GPU):
    uvicorn app.server_local:app --host 0.0.0.0 --port 8000
"""
from .api import create_app
from .pipeline import DurianPipeline

app = create_app(DurianPipeline())
