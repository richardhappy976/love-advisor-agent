"""测试用 Fake LLM 客户端

复刻 BonsaiClient 的最小接口（generate / generate_stream / generate_with_image /
generate_structured），返回预设文本，避免测试依赖真实模型。
"""

from typing import Optional


class FakeLLMClient:
    def __init__(self, responses=None):
        # 支持按调用顺序返回，或单一固定响应
        self.responses = list(responses or [])
        self.calls = []

    def _next(self) -> str:
        self.calls.append(1)
        if self.responses:
            return self.responses.pop(0)
        return "{}"

    async def generate(self, prompt="", system_prompt=None, **kwargs) -> str:
        return self._next()

    async def generate_stream(self, prompt="", system_prompt=None, **kwargs):
        text = self._next()
        yield text

    async def generate_with_image(self, prompt="", image_path="", system_prompt=None, **kwargs) -> str:
        return self._next()

    async def generate_structured(self, prompt="", system_prompt=None, **kwargs) -> str:
        return self._next()

    async def close(self):
        pass
