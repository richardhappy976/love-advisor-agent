# 压测操作手册

## 前置条件

1. **后端已启动**（真实模型环境）：
   ```bash
   # 先起 LLM 服务
   cd /path/to/bonsai-mlx-api && ./start_server.sh
   # 再起业务服务
   cd love-advisor-agent
   API_TOKEN=your-token python -m src.api.server
   ```

2. **安装 locust**：
   ```bash
   pip install locust
   ```

## 快速开始（无 UI，跑 3 分钟）

```bash
cd love-advisor-agent

API_TOKEN=your-token locust \
  -f locustfile.py \
  --host http://127.0.0.1:8000 \
  --users 10 --spawn-rate 2 \
  --headless --run-time 3m
```

## 用 Web UI 实时观察

```bash
locust -f locustfile.py --host http://127.0.0.1:8000 \
  --users 20 --spawn-rate 5
# 打开 http://localhost:8089，填 users/spawn-rate 后 Start
```

## 三个压测场景

| 场景 | 命令加 | 说明 |
|---|---|---|
| 普通咨询 | `SCENARIO=consult` | 只测同步 /consult |
| 流式输出 | `SCENARIO=stream` | 只测 SSE /consult/stream |
| 混合（默认） | 不加 | 8:3 比例混合 consult + stream |

```bash
SCENARIO=stream API_TOKEN=x locust -f locustfile.py \
  --host http://127.0.0.1:8000 --users 10 --spawn-rate 2 --headless --run-time 2m
```

## 关键观察指标（配合 Grafana）

打开 `http://localhost:3000`（Prometheus + Grafana 已起时），对照看：

| Locust 指标 | Grafana 指标 | 判断 |
|---|---|---|
| 503 占比 | `love_advisor_llm_queue_depth` | 503 越多说明 `LLM_MAX_CONCURRENCY` 该调低/扩 LLM 服务 |
| 504 占比 | `love_advisor_stage_duration_ms` | 504 说明单次咨询超 `REQUEST_TIMEOUT_SECONDS` |
| P95 响应时间 | `love_advisor_request_duration_ms` | P95 应随并发线性而非指数上升 |
| 失败率 | `love_advisor_llm_calls_total{result="error"}` | 失败率突增 → LLM 服务崩溃或 OOM |

## 结果解读（重要）

- **503 过载快速失败是「预期对」的行为**：它说明准入控制挡住了堆积，而不是让后面所有请求一起 504。
- **健康的状态**：`/health/live` 1000ms 内返回；503 有但可控；P95 不随并发指数暴涨。
- **危险信号**：出现大量 504（处理超时）、`/health/live` 也超时（服务被打挂）、或 `llm_calls_total{result="error"}` 持续上升（LLM 服务 OOM）。

## 调优闭环

1. 跑一次 baseline（默认 `LLM_MAX_CONCURRENCY=2`），记下 P95 + 503 率
2. 调 `LLM_MAX_CONCURRENCY=4` 重跑，看 P95 下降多少、503 是否减少
3. 若 P95 反而上升（模型内部排队），说明单卡到顶 → 该扩 LLM 服务，而非继续加并发
