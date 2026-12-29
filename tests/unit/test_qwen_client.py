"""本地 Qwen3 客户端请求与思考链隔离测试。"""

import asyncio
import json

import httpx

from src.llm.bonsai_client import BonsaiClient
from src.utils.settings import get_settings


def test_qwen_request_uses_configured_model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "mlx-community/Qwen3-1.7B-4bit")
    monkeypatch.setenv("LLM_ENABLE_THINKING", "true")
    get_settings.cache_clear()
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {
            "content": '{"ok": true}', "reasoning_content": "private reasoning"
        }}]})

    async def run():
        client = BonsaiClient(base_url="http://test")
        client.cache_enabled = False
        await client.client.aclose()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        try:
            result = await client.generate("返回 JSON")
            assert result == '{"ok": true}'
        finally:
            await client.client.aclose()

    try:
        asyncio.run(run())
        assert captured[0]["model"] == "mlx-community/Qwen3-1.7B-4bit"
        assert captured[0]["enable_thinking"] is True
    finally:
        get_settings.cache_clear()


def test_stream_skips_reasoning_content(monkeypatch):
    monkeypatch.setenv("LLM_ENABLE_THINKING", "true")
    get_settings.cache_clear()
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "private"}}]},
            {"choices": [{"delta": {"content": '{"ok": true}'}}]},
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async def run():
        client = BonsaiClient(base_url="http://test")
        await client.client.aclose()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        try:
            chunks = [chunk async for chunk in client.generate_stream("返回 JSON")]
            assert "".join(chunks) == '{"ok": true}'
        finally:
            await client.client.aclose()

    try:
        asyncio.run(run())
        assert captured[0]["enable_thinking"] is True
        assert captured[0]["stream"] is True
    finally:
        get_settings.cache_clear()
