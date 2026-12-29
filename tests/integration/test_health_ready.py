"""就绪探针在模型服务及索引可用时返回成功。"""

from types import SimpleNamespace

import httpx
import pytest

from src.api import server


@pytest.mark.asyncio
async def test_health_ready_with_local_llm(monkeypatch):
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"status": "ok"}))
    )
    monkeypatch.setattr(
        server.analysis_agent,
        "llm_client",
        SimpleNamespace(client=client, base_url="http://local"),
    )
    monkeypatch.setattr(
        server.research_agent,
        "retriever",
        SimpleNamespace(bm25_index=object()),
    )
    try:
        response = await server.health_ready()
        assert response.status_code == 200
        assert b'"llm":true' in response.body
    finally:
        await client.aclose()
