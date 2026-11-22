"""API FastAPI dùng chung cho cả chạy local (Kaggle/máy có GPU) và Modal.
`backend` là đối tượng có 2 hàm: diagnose(image_bytes, question) và ask(vlm, question)."""
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config as C


class AskBody(BaseModel):
    vlm: dict
    question: str = ""


def _clean_question(q, required=False):
    q = (q or "").strip()
    if not q and required:
        raise HTTPException(400, "Vui lòng nhập câu hỏi.")
    if len(q) > C.MAX_QUESTION_CHARS:
        raise HTTPException(400, f"Câu hỏi tối đa {C.MAX_QUESTION_CHARS} ký tự")
    return q


def create_app(backend):
    app = FastAPI(title="Chẩn đoán bệnh lá sầu riêng")

    @app.get("/")
    def index():
        return FileResponse(C.STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/warmup")
    async def warmup():
        """Trang vừa mở thì gọi để GPU nạp model sẵn, không chờ kết quả."""
        if hasattr(backend, "warmup"):
            await run_in_threadpool(backend.warmup)
        return {"ok": True}

    async def _read_image(image):
        if image.content_type not in ("image/jpeg", "image/png", "image/webp"):
            raise HTTPException(400, "Định dạng không hỗ trợ. Vui lòng chọn ảnh JPG hoặc PNG.")
        data = await image.read()
        if len(data) > C.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Ảnh vượt quá 8MB. Vui lòng chọn ảnh nhỏ hơn.")
        return data

    @app.post("/api/diagnose")
    async def diagnose(image: UploadFile = File(...), question: str = Form("")):
        """Gọi một lần cả hai bước (giữ lại cho tiện thử nghiệm)."""
        return await run_in_threadpool(backend.diagnose, await _read_image(image), _clean_question(question))

    @app.post("/api/analyze")
    async def analyze(image: UploadFile = File(...)):
        """Bước 1: chỉ nhận diện ảnh (nhanh), để giao diện hiện tên bệnh trước."""
        return await run_in_threadpool(backend.analyze, await _read_image(image))

    @app.post("/api/report")
    async def report(body: AskBody):
        """Bước 2: viết các mục triệu chứng, nguyên nhân, điều trị, phòng ngừa (và trả lời câu hỏi nếu có)."""
        return await run_in_threadpool(backend.report, body.vlm, _clean_question(body.question))

    @app.post("/api/ask")
    async def ask(body: AskBody):
        return await run_in_threadpool(backend.ask, body.vlm, _clean_question(body.question, required=True))

    return app
