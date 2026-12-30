"""Đo TTFT, TPOT, p95, token/giây và mức dùng KV cache của server vLLM.

Cần 2 biến môi trường: VLLM_URL (không kèm /v1) và VLLM_API_KEY
Chạy:  python bench.py            (1, 5, 20 người dùng)
       python bench.py 1 10 40    (tự chọn mức)
"""
import asyncio
import os
import random
import re
import statistics
import sys
import time
import urllib.request

from openai import AsyncOpenAI

URL = os.environ["VLLM_URL"].rstrip("/").removesuffix("/v1")
client = AsyncOpenAI(
    base_url=URL + "/v1", api_key=os.environ["VLLM_API_KEY"], timeout=900, max_retries=0
)
WORDS = "shop order price product return refund ship skin cream policy date user".split()
OUT_TOKENS = 300


def make_prompt():
    # Mỗi prompt bắt đầu khác nhau để prefix cache không làm số đo đẹp giả.
    return f"{random.random()} " + " ".join(random.choices(WORDS, k=2000))


async def one_request():
    start = time.perf_counter()
    first, usage = None, None
    stream = await client.chat.completions.create(
        model="qwen",
        messages=[{"role": "user", "content": make_prompt()}],
        max_tokens=OUT_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"ignore_eos": True},  # luôn sinh đủ 300 token để so công bằng
    )
    async for chunk in stream:
        if first is None and chunk.choices and chunk.choices[0].delta.content:
            first = time.perf_counter()
        if chunk.usage:
            usage = chunk.usage
    end = time.perf_counter()
    return {
        "ttft": first - start,
        "tpot": (end - first) / (usage.completion_tokens - 1),
        "e2e": end - start,
        "in": usage.prompt_tokens,
        "out": usage.completion_tokens,
    }


def read_kv():
    text = urllib.request.urlopen(URL + "/metrics", timeout=10).read().decode()
    m = re.search(r"^vllm:kv_cache_usage_perc(?:\{.*?\})?\s+(\S+)", text, re.M)
    return float(m.group(1)) if m else None


async def watch_kv(peak):
    while True:
        try:
            v = await asyncio.to_thread(read_kv)
            if v is not None:
                peak[0] = max(peak[0] or 0, v)
        except Exception:
            pass
        await asyncio.sleep(0.5)


def pct(values, p):
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]


async def run(users):
    total = max(20, users * 4)
    sem = asyncio.Semaphore(users)
    errors = []

    async def worker():
        async with sem:
            try:
                return await one_request()
            except Exception as e:
                errors.append(repr(e))

    peak = [None]
    watcher = asyncio.create_task(watch_kv(peak))
    start = time.perf_counter()
    rows = [r for r in await asyncio.gather(*(worker() for _ in range(total))) if r]
    wall = time.perf_counter() - start
    watcher.cancel()

    if errors:
        print(f"  ! {len(errors)}/{total} request lỗi, ví dụ: {errors[0][:200]}")
    if len(rows) < 2:
        return
    ttft, tpot, e2e = ([r[k] for r in rows] for k in ("ttft", "tpot", "e2e"))
    kv = "?" if peak[0] is None else f"{peak[0]:.1%}"
    print(
        f"{users:>5} | {pct(ttft,50):>7.2f} | {pct(ttft,95):>7.2f} | "
        f"{pct(tpot,50)*1000:>7.1f} | {pct(e2e,50):>7.1f} | {pct(e2e,95):>7.1f} | "
        f"{sum(r['out'] for r in rows)/wall:>7.1f} | {kv:>6} | "
        f"{statistics.mean(r['in'] for r in rows):>6.0f}"
    )


async def main():
    print("Đang đánh thức server (lần đầu có thể mất vài phút)...")
    for _ in range(90):
        try:
            await one_request()
            break
        except Exception as e:
            last = e
            if getattr(e, "status_code", None) in (400, 401, 404):
                sys.exit(f"Cấu hình sai, kiểm tra URL/API key: {e}")
            await asyncio.sleep(10)
    else:
        sys.exit(f"Server không phản hồi: {last!r}")
    print("users | TTFTp50 | TTFTp95 | TPOT ms | E2E p50 | E2E p95 |   tok/s | KV max | prompt")
    for users in map(int, sys.argv[1:] or ["1", "5", "20"]):
        await run(users)


asyncio.run(main())
