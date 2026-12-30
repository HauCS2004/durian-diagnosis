"""Gọi Qwen2.5-7B trên server vLLM (inference/vllm_server.py) thay cho model.generate()."""
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class VLLMClient:
    def __init__(self, url, client=None):
        self.url = url.rstrip("/").removesuffix("/v1")
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=self.url + "/v1", api_key=os.environ["VLLM_API_KEY"],
                            timeout=120, max_retries=0)
        self.client = client

    def _healthy(self):
        try:
            return urllib.request.urlopen(self.url + "/health", timeout=10).status == 200
        except Exception:
            return False

    def wait_ready(self, max_sec=600):
        """GPU đang tắt thì request đầu sẽ bật nó; chờ tới khi model nạp xong."""
        end = time.time() + max_sec
        while time.time() < end:
            if self._healthy():
                return
            time.sleep(2)
        raise RuntimeError("Server vLLM chưa sẵn sàng, xem: modal app logs qwen-vllm")

    def wake(self):
        threading.Thread(target=self._healthy, daemon=True).start()

    def _one(self, system, user, max_tokens):
        r = self.client.chat.completions.create(
            model="qwen",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=0,                              # giống do_sample=False
            extra_body={"repetition_penalty": 1.05},    # mặc định của Qwen2.5, generate() cũng đang dùng
        )
        return r.choices[0].message.content or ""

    def generate(self, system, users, max_tokens):
        """Gửi các mục cùng lúc; vLLM tự gộp bằng continuous batching. Trả về đúng thứ tự."""
        self.wait_ready()
        with ThreadPoolExecutor(max_workers=len(users)) as ex:
            return list(ex.map(lambda u: self._one(system, u, max_tokens), users))
