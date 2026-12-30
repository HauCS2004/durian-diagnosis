"""Chặn token chữ Hán/Nhật/Hàn/toàn khổ ngay trong vLLM.

Cùng quy tắc với lớp BanTokens trong app/pipeline.py, để chất lượng so sánh được.
vLLM nạp bằng:  --logits-processors ban_cjk:BanCJK
"""


def byte_decoder():
    """Bảng ký tự -> byte của tokenizer kiểu GPT-2/Qwen."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    table = {chr(b): b for b in keep}
    table.update({chr(256 + i): b for i, b in enumerate(rest)})
    return table


def cjk_token_ids(vocab):
    dec = byte_decoder()

    def is_cjk(tok):
        try:
            raw = [dec[ch] for ch in tok]
        except KeyError:
            return False
        return any(0xE3 <= x <= 0xED or x == 0xEF for x in raw)

    return sorted(i for t, i in vocab.items() if is_cjk(t))


try:
    import torch
    from vllm.v1.sample.logits_processor import LogitsProcessor
except ImportError:  # chạy unit test trong CI: không cần cài vLLM
    LogitsProcessor = object


class BanCJK(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer)
        ids = cjk_token_ids(tok.get_vocab())
        self.ids = torch.tensor(ids, dtype=torch.long, device=device)
        print(f"[BanCJK] chặn {len(ids)} token", flush=True)

    def apply(self, logits):
        logits[:, self.ids] = -float("inf")
        return logits

    def is_argmax_invariant(self):
        return False  # có thể đổi token được chọn khi temperature=0

    def update_state(self, batch_update):
        pass  # luật giống nhau cho mọi request nên không cần trạng thái
