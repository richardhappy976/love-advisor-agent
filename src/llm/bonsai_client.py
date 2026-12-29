"""Bonsai LLM 客户端

支持文本生成和多模态（视觉理解）
优化：SSE 流式输出、连接池复用、多级响应缓存
"""

import httpx
import asyncio
import hashlib
import json
import random
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional, AsyncIterator
import logging

from ..utils.cache import get_cache
from ..utils.opt_config import get_opt_config
from ..utils.settings import get_settings
from ..api.security import get_request_id

logger = logging.getLogger(__name__)


def _record_cache(hit: bool) -> None:
    try:
        from ..monitoring.metrics import record_cache
        record_cache(hit)
    except Exception:
        pass


def _record_llm_call(agent: str, duration_ms: float, ok: bool) -> None:
    try:
        from ..monitoring.metrics import record_llm_call
        record_llm_call(agent, duration_ms, ok)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# 全局推理并发闸门
#
# 关键点：AnalysisAgent / StrategyAgent / VisionAgent 各自 new 一个 BonsaiClient，
# 但背后是同一个本地推理服务（单卡、单模型）。如果每个 client 各限各的，
# 实际并发数会成倍放大，把模型压到 OOM 或排队到分钟级。
# 因此信号量按 base_url 在模块级共享，与 client 实例数无关。
# ---------------------------------------------------------------------------
_SEMAPHORES: Dict[str, asyncio.Semaphore] = {}
_SEM_LOCK = asyncio.Lock()
_QUEUE_DEPTH = {"current": 0}


async def _get_semaphore(base_url: str) -> asyncio.Semaphore:
    """按推理服务地址获取共享信号量（首次访问时创建）"""
    sem = _SEMAPHORES.get(base_url)
    if sem is None:
        async with _SEM_LOCK:
            sem = _SEMAPHORES.get(base_url)
            if sem is None:
                limit = get_settings().llm_max_concurrency
                sem = asyncio.Semaphore(limit)
                _SEMAPHORES[base_url] = sem
                logger.info(f"LLM 并发闸门初始化: {base_url} max_concurrency={limit}")
    return sem


def get_queue_stats() -> Dict[str, int]:
    """供 /metrics 与 /stats 使用的排队指标"""
    return {"waiting_or_running": _QUEUE_DEPTH["current"]}


class LLMOverloadedError(RuntimeError):
    """推理队列已满，应快速失败（由 API 层映射为 503 + Retry-After）"""


class BonsaiClient:
    """本地推理服务客户端（OpenAI 兼容接口，默认对接 Qwen3-1.7B）

    优化特性：
    - SSE 流式输出（generate_stream，降低首字延迟）
    - 连接池复用（keep-alive，减少 TCP 建连）
    - 多级缓存（相同 prompt + 参数直接命中，跳过推理）

    KV Cache 复用在服务端实现（bonsai-mlx-api 按最长公共前缀复用），
    客户端只需保证 system prompt 稳定放在消息最前面。

    思考链：服务端把 Qwen3 的思考内容放进 reasoning_content，非流式取 content 即为正文；
    流式时 reasoning 增量直接丢弃，保证上层拼出的文本可以直接解析 JSON。
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
    ):
        settings = get_settings()
        self.base_url = (base_url or settings.bonsai_api_url).rstrip("/")
        self.timeout = timeout or settings.llm_timeout_seconds
        self.max_retries = settings.llm_max_retries
        self.retry_backoff = settings.llm_retry_backoff
        self.max_queue_size = settings.max_queue_size
        self.model_name = settings.llm_model
        self.enable_thinking = settings.llm_enable_thinking

        llm_cfg = get_opt_config().get("llm", {})
        # 连接池：本地单机推理服务，少量长连接即可
        limits = httpx.Limits(
            max_connections=llm_cfg.get("max_connections", 10),
            max_keepalive_connections=llm_cfg.get("max_keepalive_connections", 5),
            keepalive_expiry=llm_cfg.get("keepalive_expiry", 30.0),
        )
        headers = {}
        if settings.bonsai_api_key:
            headers["Authorization"] = f"Bearer {settings.bonsai_api_key}"
        self.client = httpx.AsyncClient(
            timeout=self.timeout, limits=limits, headers=headers
        )

        self.cache_enabled = llm_cfg.get("cache_enabled", True)
        self.cache_ttl = llm_cfg.get("cache_ttl", 3600)

    @asynccontextmanager
    async def _admission(self):
        """准入控制：排队上限 + 并发闸门

        - 队列已满立刻抛 LLMOverloadedError（上层转 503），避免请求堆积到超时
        - 拿到闸门后才真正发请求，保证同时打到模型的请求数 <= max_concurrency
        """
        if _QUEUE_DEPTH["current"] >= self.max_queue_size:
            raise LLMOverloadedError(
                f"推理队列已满（{_QUEUE_DEPTH['current']}/{self.max_queue_size}），请稍后重试"
            )
        _QUEUE_DEPTH["current"] += 1
        try:
            sem = await _get_semaphore(self.base_url)
            async with sem:
                yield
        finally:
            _QUEUE_DEPTH["current"] -= 1

    async def _post_with_retry(self, url: str, payload: Dict[str, Any]) -> httpx.Response:
        """POST + 指数退避重试（仅对可恢复错误重试）"""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.post(url, json=payload)
                # 4xx（除 429）属于请求本身问题，重试无意义
                if response.status_code == 429 or response.status_code >= 500:
                    response.raise_for_status()
                return response
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError,
                    httpx.HTTPStatusError) as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt >= self.max_retries:
                    raise
                last_exc = e
                delay = self.retry_backoff ** attempt + random.uniform(0, 0.3)
                logger.warning(
                    "LLM 请求失败，%0.2fs 后重试 (%d/%d): %s",
                    delay, attempt + 1, self.max_retries, e,
                    extra={"request_id": get_request_id()},
                )
                await asyncio.sleep(delay)
        raise last_exc if last_exc else RuntimeError("LLM 请求失败")

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> List[Dict[str, str]]:
        """构造消息（system prompt 固定在前，便于服务端前缀 KV Cache 命中）"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> AsyncIterator[str]:
        """流式生成（SSE）

        Yields:
            生成的文本片段
        """
        payload = {
            "model": self.model_name,
            "messages": self._build_messages(prompt, system_prompt),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "enable_thinking": self.enable_thinking,
            "stream": True,
        }

        try:
            async with self.client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break

                    data = json.loads(data_str)
                    if "error" in data:
                        raise RuntimeError(f"Bonsai 流式生成出错: {data['error']}")
                    if "usage" in data:
                        logger.debug(f"Bonsai 流式统计: {data['usage']}")

                    # 只取正文；enable_thinking 时服务端把思考过程放在 reasoning_content
                    content = data["choices"][0].get("delta", {}).get("content")
                    if content:
                        yield content

        except httpx.HTTPError as e:
            logger.error(f"Bonsai 流式 API 请求失败: {e}")
            raise

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        stop: Optional[List[str]] = None,
    ) -> str:
        """文本生成

        Args:
            prompt: 用户输入
            system_prompt: 系统提示词
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: Top-p 采样
            top_k: Top-k 采样
            repetition_penalty: 重复惩罚（>1.0 抑制重复）
            stop: 停止词列表

        Returns:
            生成的文本
        """

        # 构造消息
        messages = self._build_messages(prompt, system_prompt)

        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "enable_thinking": self.enable_thinking,
        }

        if stop:
            payload["stop"] = stop

        # 多级缓存：key 覆盖全部请求参数，任一参数变化都不会误命中
        cache_key = None
        if self.cache_enabled:
            digest = hashlib.sha256(
                json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            cache_key = f"llm:{digest}"
            cached = get_cache().get(cache_key)
            if cached is not None:
                logger.info("LLM 缓存命中，跳过推理")
                _record_cache(True)
                return cached

        try:
            async with self._admission():
                response = await self._post_with_retry(
                    f"{self.base_url}/v1/chat/completions", payload
                )

            result = response.json()
            generated_text = result["choices"][0]["message"]["content"]
            if "usage" in result:
                logger.debug(f"Bonsai 推理统计: {result['usage']}")

            if cache_key:
                get_cache().set(cache_key, generated_text, ttl=self.cache_ttl)
                _record_cache(False)

            return generated_text

        except LLMOverloadedError:
            raise
        except httpx.HTTPError as e:
            logger.error(
                f"Bonsai API 请求失败: {e}", extra={"request_id": get_request_id()}
            )
            raise
        except Exception as e:
            logger.error(
                f"生成文本时出错: {e}", extra={"request_id": get_request_id()}
            )
            raise

    async def generate_with_image(
        self,
        prompt: str,
        image_path: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> str:
        """多模态生成（文本 + 图片）

        Args:
            prompt: 用户输入
            image_path: 图片路径
            system_prompt: 系统提示词
            max_tokens: 最大生成 token 数
            temperature: 温度参数

        Returns:
            生成的文本

        Raises:
            RuntimeError: 当前模型不支持图片输入（Qwen3-1.7B 是纯文本模型）
        """

        import base64
        from pathlib import Path

        # 读取图片并编码
        image_file = Path(image_path)
        if not image_file.exists():
            raise FileNotFoundError(f"图片不存在: {image_path}")

        # Qwen3-1.7B 为纯文本模型：截图识别在 VisionAgent 中已用 PaddleOCR 完成，
        # 这里直接给出明确错误，避免把 base64 图片发给纯文本服务后静默生成胡话
        if "qwen3" in self.model_name.lower():
            raise RuntimeError(
                f"当前推理模型 {self.model_name} 不支持图片输入；"
                "截图请使用 VisionAgent 的 OCR 流程（use_llm_assist 只做文本纠错）"
            )

        with open(image_file, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        # 构造消息（多模态格式）
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 用户消息包含图片和文本
        user_message = {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_data}"
                    }
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
        messages.append(user_message)

        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        try:
            async with self._admission():
                response = await self._post_with_retry(
                    f"{self.base_url}/v1/chat/completions", payload
                )

            result = response.json()
            generated_text = result["choices"][0]["message"]["content"]

            return generated_text

        except httpx.HTTPError as e:
            logger.error(f"Bonsai 多模态 API 请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"多模态生成时出错: {e}")
            raise

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        expected_format: str = "json",
        max_tokens: int = 2048,
    ) -> str:
        """结构化生成（JSON 输出）

        Args:
            prompt: 用户输入（应包含格式说明）
            system_prompt: 系统提示词
            expected_format: 期望的输出格式（json/yaml）
            max_tokens: 最大生成 token 数

        Returns:
            生成的结构化文本
        """

        # 在 prompt 中强调输出格式
        format_instruction = f"\n\n请以 {expected_format.upper()} 格式输出结果。"
        enhanced_prompt = prompt + format_instruction

        return await self.generate(
            prompt=enhanced_prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=0.3,  # 降低温度以获得更确定的输出
        )

    async def close(self):
        """关闭客户端"""
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
