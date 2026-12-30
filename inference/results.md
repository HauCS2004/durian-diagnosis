# Tối ưu bước viết báo cáo (Qwen2.5-7B)

Ngày đo: 30/12/2026. Đo bằng `bench_report.py`: 5 bệnh x 4 lượt = 20 báo cáo, mỗi báo cáo 4 mục, gửi lần lượt (1 người dùng).
Dùng kết quả nhận diện mẫu nên không gồm thời gian VLM đọc ảnh.

## Tốc độ

| Cấu hình | GPU | LLM p50, lần đầu mỗi bệnh | LLM p50, 20 lần | LLM p95 | Phía người gọi p50 |
|---|---|---|---|---|---|
| `generate()`, NF4 4-bit | T4 | 22,98 s | 22,93 s | 28,79 s | 26,52 s |
| `generate()`, NF4 4-bit | L4 | 11,72 s | 11,66 s | 13,42 s | 13,35 s |
| vLLM, AWQ 4-bit | T4 + L4 | 4,01 s | 3,04 s | 4,13 s | 4,94 s |
| **vLLM, GPTQ-Int8** | T4 + L4 | **6,74 s** | **5,51 s** | **7,72 s** | **8,52 s** |

Lấy cột "lần đầu mỗi bệnh" để so sánh, vì các lượt sau vLLM dùng lại cache của prompt đã gặp.

Tách nguồn gốc mức tăng tốc (T4 `generate()` -> vLLM Int8, khoảng 3,4 lần):

- Đổi GPU T4 -> L4: khoảng 2,0 lần
- Đổi `generate()` 4-bit -> vLLM Int8, cùng chạy LLM trên L4: khoảng 1,7 lần

## Chất lượng (kiểm tra nhanh, 5 báo cáo)

| Cấu hình | Mục thiếu mã nguồn | Mục điều trị thiếu mã | Mục có chữ lỗi |
|---|---|---|---|
| `generate()` NF4, T4 | 8/20 | 2/5 | 0 |
| `generate()` NF4, L4 | 8/20 | 2/5 | 0 |
| vLLM AWQ | 9/20 | 5/5 | 6 |
| **vLLM GPTQ-Int8** | **4/20** | **0/5** | **0** |

## Bộ nhớ (vLLM AWQ, L4)

- Trọng số 5,29 GiB, KV cache 12,83 GiB = 240.272 token
- 12,83 GiB / 240.272 token = khoảng 56 KiB mỗi token, đúng như công thức 2 x 28 x 4 x 128 x 2 byte

## Quyết định

Chọn GPTQ-Int8 thay cho AWQ: chậm hơn nhưng không mất mã nguồn ở mục điều trị và không có chữ lỗi.

## Giới hạn

- Chỉ 5 đầu vào khác nhau; mới kiểm tra có mã nguồn, chưa kiểm tra mã có đúng nội dung.
- Chưa chạy lại đánh giá cấp phát biểu (con số 2,7% là của cấu hình cũ).
- Bản vLLM dùng 2 GPU, tốn hơn bản 1 GPU L4.
- Chưa đo khi nhiều người dùng cùng lúc.
