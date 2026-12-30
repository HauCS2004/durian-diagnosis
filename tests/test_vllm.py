import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))

from app.llm_vllm import VLLMClient
from ban_cjk import byte_decoder, cjk_token_ids


def test_ban_cjk_keeps_vietnamese():
    enc = {b: c for c, b in byte_decoder().items()}
    assert len(enc) == 256
    words = ["bệnh", " đốm rong", "–", "abc_001", "中文", "한국", "ひ", "，"]
    vocab = {"".join(enc[b] for b in w.encode()): i for i, w in enumerate(words)}
    assert cjk_token_ids(vocab) == [4, 5, 6, 7]


def test_generate_runs_parallel_and_keeps_order(monkeypatch):
    calls = []

    def create(**kw):
        calls.append(kw)
        u = kw["messages"][1]["content"]
        time.sleep(0.3 if u == "a" else 0.1)
        return NS(choices=[NS(message=NS(content=u.upper()))])

    c = VLLMClient("https://x/v1/", client=NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(c, "_healthy", lambda: True)
    t0 = time.time()
    assert c.generate("sys", ["a", "b", "c", "d"], 320) == ["A", "B", "C", "D"]
    assert time.time() - t0 < 0.55
    assert c.url == "https://x"
    assert calls[0]["temperature"] == 0 and calls[0]["max_tokens"] == 320
