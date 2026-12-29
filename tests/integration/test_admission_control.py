"""准入控制压测（进程内仿真，不用真实 LLM）

验证三条关键行为：
1. 并发闸门：同时打向"模型"的请求数 ≤ LLM_MAX_CONCURRENCY
2. 全局共享：多个 BonsaiClient 实例共享同一信号量（不因实例数放大并发）
3. 队列上限：超出 MAX_QUEUE_SIZE 的请求快速失败（LLMOverloadedError）

运行：
    LLM_MAX_CONCURRENCY=2 MAX_QUEUE_SIZE=8 python tests/integration/test_admission_control.py
"""

import asyncio
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 必须在 import bonsai_client 前设置（settings 用 lru_cache）
os.environ.setdefault("LLM_MAX_CONCURRENCY", "2")
os.environ.setdefault("MAX_QUEUE_SIZE", "8")

from src.llm.bonsai_client import (  # noqa: E402
    BonsaiClient,
    LLMOverloadedError,
    _QUEUE_DEPTH,
    _SEMAPHORES,
)


class SlowFakeLLM:
    """固定延迟，统计峰值并发"""

    def __init__(self, delay=0.15):
        self.delay = delay
        self.active = 0
        self.peak_active = 0

    async def generate(self, **kwargs):
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            return "{}"
        finally:
            self.active -= 1


def _client():
    return BonsaiClient(base_url="http://fake", timeout=30)


def _reset():
    _QUEUE_DEPTH["current"] = 0
    _SEMAPHORES.clear()


@pytest.mark.asyncio
async def test_concurrency_gate():
    """8 个请求，峰值并发必须 ≤ 2"""
    _reset()
    llm = SlowFakeLLM()
    client = _client()

    async def one():
        async with client._admission():
            await llm.generate()

    await asyncio.gather(*[one() for _ in range(8)])
    assert llm.peak_active <= 2, f"峰值并发 {llm.peak_active} > 2"
    assert _QUEUE_DEPTH["current"] == 0, f"队列计数泄漏: {_QUEUE_DEPTH['current']}"
    print(f"✓ 并发闸门：8 请求峰值并发 = {llm.peak_active}（≤2），计数归零")


@pytest.mark.asyncio
async def test_global_semaphore_shared():
    """4 个独立 client 实例共享闸门"""
    _reset()
    llm = SlowFakeLLM()
    clients = [_client() for _ in range(4)]

    async def via(c):
        async with c._admission():
            await llm.generate()

    await asyncio.gather(*[via(c) for c in clients])
    assert llm.peak_active <= 2, f"4 个 client 放大并发: {llm.peak_active}"
    print(f"✓ 跨实例共享闸门：4 个 client 峰值并发 = {llm.peak_active}（≤2）")


@pytest.mark.asyncio
async def test_queue_overflow_fast_fail():
    """队列满后，新请求立刻抛 LLMOverloadedError"""
    _reset()
    client = _client()
    limit = client.max_queue_size  # =8

    held = []

    async def hold():
        entry = client._admission()
        await entry.__aenter__()          # 占住一个 slot（含闸门）
        held.append(entry)

    # 先占满闸门(2) + 队列(剩余 6) => 8 个，第 9 个必溢出
    holders = [asyncio.create_task(hold()) for _ in range(limit)]
    await asyncio.sleep(0.1)

    overflowed = False
    try:
        async with client._admission():
            pass
    except LLMOverloadedError:
        overflowed = True

    # 集中释放
    for e in held:
        await e.__aexit__(None, None, None)
    for t in holders:
        t.cancel()

    assert overflowed, "队列已满但未拒绝新请求"
    print(f"✓ 队列上限 {limit}：第 {limit+1} 个请求被快速拒绝（LLMOverloadedError）")


async def main():
    await test_concurrency_gate()
    await test_global_semaphore_shared()
    await test_queue_overflow_fast_fail()
    print("\n准入控制全部通过 ✅")


if __name__ == "__main__":
    asyncio.run(main())
