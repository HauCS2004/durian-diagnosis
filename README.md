# Chẩn đoán bệnh lá sầu riêng: VLM + RAG + LLM

Hệ thống nhận ảnh lá sầu riêng, dùng Qwen2.5-VL-3B đã fine-tune (QLoRA) để nhận diện 6 lớp, truy xuất kho tri thức tiếng Việt 734 đoạn (BGE-M3 + Qdrant + bge-reranker-v2-m3), rồi để Qwen2.5-7B viết câu trả lời có trích nguồn. Cấu hình deploy là **C3 (dense + reranker)**, đúng cấu hình được chọn trong bài báo.

```
Ảnh + câu hỏi → VLM (nhãn, thuộc tính, mô tả, độ tin cậy) → truy vấn (tên bệnh + câu hỏi)
→ Qdrant lọc theo bệnh, lấy 20 đoạn → reranker giữ 5 đoạn → LLM viết câu trả lời có [mã nguồn]
```

## Cấu trúc

```
app/
  config.py         cấu hình, tên model, ngưỡng τ = 0,87, bảng tên lớp
  text_utils.py     xử lý chuỗi thuần Python (có unit test)
  prompts.py        system prompt và mẫu câu hỏi cho LLM
  pipeline.py       nạp model, VLM, độ tin cậy, truy xuất C3, LLM (cần GPU)
  api.py            FastAPI: GET /, POST /api/diagnose, POST /api/ask
  server_local.py   chạy tất cả trong 1 tiến trình (Kaggle / máy có GPU)
static/index.html   giao diện tiếng Việt
modal_app.py        deploy lên Modal (GPU serverless)
scripts/extract_vlm_questions.py
tests/              unit test chạy trong CI
.github/workflows/deploy.yml   CI/CD: test rồi tự deploy khi push lên main
```

## Bước 1: Chuẩn bị file từ Kaggle

Cần 3 thứ, đều đang nằm trong các dataset Kaggle của bạn:

| File | Lấy ở đâu | Để vào |
|---|---|---|
| `RAG_v9.json` | dataset đã gắn vào notebook rag-c1-c4-test | `data/RAG_v9.json` |
| `test.jsonl` | `data_new/test.jsonl` | chỉ dùng để chạy script bên dưới |
| Thư mục adapter `qwen2.5-vl-durian-neutral/` | output của notebook vlm-fintue-v2 (file zip) | Modal Volume (bước 3) hoặc `models/` khi chạy local |

Lấy đúng 3 câu hỏi cố định mà VLM đã được fine-tune:

```bash
python scripts/extract_vlm_questions.py path/to/data_new/test.jsonl
# -> tạo data/vlm_questions.json
```

Đừng tự gõ lại câu hỏi: VLM chỉ trả lời đúng định dạng khi nhận đúng câu đã dùng lúc huấn luyện.

## Bước 2: Chạy thử nhanh trên Kaggle (demo tạm thời)

Dùng khi cần demo gấp. Link chỉ sống khi notebook còn chạy. Bật **Internet** và **GPU T4 x2** trong notebook.

```python
!git clone https://github.com/<tên-bạn>/durian-diagnosis.git   # hoặc upload project thành dataset
%cd durian-diagnosis
!pip install -q "transformers==4.57.1" peft accelerate bitsandbytes sentence-transformers qdrant-client "fastapi[standard]" python-multipart
!pip uninstall -y -q torchao

import os
os.environ["ADAPTER_PATH"] = "/kaggle/input/<dataset-adapter>/qwen2.5-vl-durian-neutral"
os.environ["KB_PATH"] = "/kaggle/input/<dataset-rag>/RAG_v9.json"

!nohup uvicorn app.server_local:app --host 0.0.0.0 --port 8000 > server.log 2>&1 &
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
!nohup ./cloudflared tunnel --url http://localhost:8000 > tunnel.log 2>&1 &
```

Chờ khoảng 3–5 phút cho model nạp xong (`!tail server.log`), rồi lấy link:

```python
!grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' tunnel.log
```

## Bước 3: Deploy thật lên Modal

Modal chạy GPU theo kiểu serverless: có request thì bật GPU, 5 phút không ai dùng thì tắt, tính tiền theo giây. Gói miễn phí có credit hằng tháng (kiểm tra mức hiện tại trên modal.com/pricing).

```bash
pip install modal
modal setup                                   # đăng nhập (mở trình duyệt)

# 1. Đưa LoRA adapter lên Volume
modal volume create durian-models
modal volume put durian-models ./qwen2.5-vl-durian-neutral /qwen2.5-vl-durian-neutral

# 2. Tải sẵn 4 model công khai về Volume (khoảng 27 GB, chạy 1 lần)
modal run modal_app.py::download_models

# 3. Deploy
modal deploy modal_app.py
```

Modal in ra link dạng `https://<workspace>--durian-diagnosis-web.modal.run`. Lần gọi đầu tiên sau một lúc không dùng sẽ chậm (vài phút) vì phải bật GPU và nạp model.

Mặc định dùng GPU `T4` (rẻ, 16 GB, giống phần cứng trong bài). Muốn nhanh hơn, đổi `GPU = "L4"` trong `modal_app.py`. `max_containers=1` giới hạn chỉ 1 GPU chạy cùng lúc để không tốn tiền ngoài ý muốn.

## Bước 4: CI/CD với GitHub Actions

1. Tạo repo GitHub, **để private** (repo chứa kho tri thức `data/RAG_v9.json`).
2. Lấy token Modal: `modal token new`, hoặc tạo trong trang Settings của Modal.
3. Vào repo → **Settings → Secrets and variables → Actions**, thêm `MODAL_TOKEN_ID` và `MODAL_TOKEN_SECRET`.
4. Push lên `main`: GitHub Actions chạy `pytest`, test qua thì tự `modal deploy`. Pull request chỉ chạy test.

## Khác biệt so với lúc đánh giá trong bài

- Chạy trên **1 GPU** thay vì 2 x T4 (VLM 4-bit, LLM 4-bit, BGE-M3 và reranker FP16 vừa khoảng 16 GB). Model, prompt và tham số giữ nguyên, nên câu trả lời tương tự, chỉ độ trễ khác.
- Ảnh tải lên được **cắt giữa về 400 x 400** như ảnh huấn luyện.
- Qdrant chạy **trong bộ nhớ** và dựng lại mỗi lần khởi động (734 đoạn chỉ mất vài giây).
- Mỗi lần chẩn đoán trả lời **1 câu hỏi**, không sinh 6 phần như bản web cũ. Câu hỏi tiếp theo dùng lại kết quả VLM, không chạy lại VLM.

## Hạn chế đã biết

- Không có lớp "ngoài phạm vi": ảnh không phải lá sầu riêng vẫn ra một tên bệnh.
- Độ trễ: VLM gọi 3 lần + 1 lượt tính độ tin cậy, LLM sinh tối đa 500 token.

## Việc nên làm tiếp

1. Streaming câu trả lời của LLM để người dùng thấy chữ hiện dần.
2. Gộp 3 lần gọi VLM thành 1, hoặc dùng ResNet18 cho nhãn.
3. Serve bằng vLLM thay cho `model.generate()`.
4. Thêm bước phát hiện ảnh ngoài phạm vi.
5. Ghi log latency và nhãn dự đoán của mỗi request.
