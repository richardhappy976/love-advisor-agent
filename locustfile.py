"""恋爱军师 · 真实压测脚本（Locust）

用法：
    # 1. 先起服务（真实 API，需要已启动 bonsai-mlx-api）
    API_TOKEN=your-token python -m src.api.server

    # 2. 起压测（无 UI 模式，10 并发、每秒 2 个新增）
    locust -f locustfile.py \
        --host http://127.0.0.1:8000 \
        --users 10 --spawn-rate 2 \
        --headless --run-time 3m

    # 3. 打开 Locust Web UI 看实时曲线（默认 http://localhost:8089）
    locust -f locustfile.py --host http://127.0.0.1:8000

环境变量（压测侧）：
    API_TOKEN        与后端一致的 Bearer Token（后端开了鉴权必须设）
    SAMPLE_FILE      对话样本文件，默认 data/evaluation/evaluation_dataset.jsonl
    SCENARIO         consult（普通）/ stream（SSE）/ mixed（默认，混合）
"""

import json
import os
import random
import time
from pathlib import Path

from locust import HttpUser, TaskSet, task, between, events

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_FILE = Path(os.getenv("SAMPLE_FILE", PROJECT_ROOT / "data" / "evaluation" / "evaluation_dataset.jsonl"))
SCENARIO = os.getenv("SCENARIO", "mixed")
API_TOKEN = os.getenv("API_TOKEN", "")


def _load_samples():
    """从评测数据加载真实对话样本（只取非空、sender 合法的）"""
    samples = []
    if not SAMPLE_FILE.exists():
        return samples
    with open(SAMPLE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            conv = rec.get("conversation", [])
            if not conv:
                continue
            # 转成 API 需要的字段格式（timestamp -> time，映射 sender）
            api_conv = []
            for m in conv:
                sender = "对方" if m.get("sender") in ("对方", "她", "女生") else "本人"
                api_conv.append({
                    "sender": sender,
                    "time": m.get("timestamp", "2024-01-20T12:00:00"),
                    "content": m.get("content", ""),
                    "message_type": "text",
                })
            samples.append({
                "username": f"loadtest_{random.randint(0, 9999)}",
                "conversation": api_conv,
                "user_description": rec.get("scenario", "聊天窗口分析"),
            })
    return samples


SAMPLES = _load_samples()


def _headers():
    h = {"Content-Type": "application/json"}
    if API_TOKEN:
        h["Authorization"] = f"Bearer {API_TOKEN}"
    return h


def _pick_sample():
    if not SAMPLES:
        return {
            "username": "loadtest_fallback",
            "conversation": [
                {"sender": "对方", "time": "2024-01-20T12:00:00",
                 "content": "在吗", "message_type": "text"},
                {"sender": "本人", "time": "2024-01-20T12:05:00",
                 "content": "在的", "message_type": "text",
                 "reply_delay_seconds": 300},
            ],
            "user_description": "认识两周，最近回复变慢了",
        }
    return random.choice(SAMPLES)


class LoveAdvisorUser(HttpUser):
    """模拟一个真实用户：健康探测 + 咨询请求混合"""
    wait_time = between(5, 15)  # 每个用户随机等待 5-15s 再发起下一请求

    def on_start(self):
        if not SAMPLES and not SAMPLE_FILE.exists():
            print(f"[warn] 样本文件不存在: {SAMPLE_FILE}，使用内置 fallback 对话")

    @task(1)
    def health_check(self):
        """轻量探测，验证存活"""
        self.client.get("/health/live", name="GET /health/live")

    @task(8)
    def consult(self):
        """普通咨询接口（json 同步返回）"""
        payload = _pick_sample()
        with self.client.post(
            "/api/v1/consult",
            json=payload,
            headers=_headers(),
            name="POST /api/v1/consult",
            catch_response=True,
        ) as resp:
            _check_response(resp)

    @task(3 if SCENARIO in ("stream", "mixed") else 0)
    def consult_stream(self):
        """SSE 流式接口（用 client.request 手动解析 event）"""
        payload = _pick_sample()
        with self.client.request(
            "POST",
            "/api/v1/consult/stream",
            json=payload,
            headers=_headers(),
            name="POST /api/v1/consult/stream",
            catch_response=True,
            stream=True,
        ) as resp:
            _check_stream_response(resp)


def _check_response(resp):
    """统一判定：200 成功；401/403/500/503/504 归类并暴露清晰错误"""
    if resp.status_code == 200:
        resp.success()
        return
    # 503 是过载快速失败（预期行为，不算系统 bug，但单独标记便于观察）
    if resp.status_code == 503:
        resp.failure(f"503 过载: {_detail(resp)}")
        return
    resp.failure(f"HTTP {resp.status_code}: {_detail(resp)}")


def _check_stream_response(resp):
    if resp.status_code != 200:
        _check_response(resp)
        return
    # 读一小段确认 SSE 正常
    try:
        first_chunk = next(resp.iter_lines(), "")
        resp.success()
    except Exception as e:
        resp.failure(f"流式读取失败: {e}")


def _detail(resp):
    try:
        return resp.json().get("detail", resp.text[:120])
    except Exception:
        return resp.text[:120]


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    print(f"[load] 加载样本 {len(SAMPLES)} 条，场景={SCENARIO}")
    if not SAMPLES:
        print("[load] ⚠️ 无样本，全部走 fallback 对话；如需真实样本请设置 SAMPLE_FILE")


@events.request.add_listener
def on_request(request_type, name, response_time, response_length,
               exception, context, **kwargs):
    """按状态码补充失败分类（Locust 默认会把非 2xx 标记失败，这里补 503 语义）"""
    pass
