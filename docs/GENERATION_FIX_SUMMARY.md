# LLM 生成问题修复总结

## 问题描述

在完整评估过程中发现两个核心问题：

### 1. JSON 解析失败
**症状**：
```
Expecting property name enclosed in double quotes: line 2 column 25 (char 26)
```

**根本原因**：
- LLM 生成的 JSON 格式不规范（单引号、尾随逗号、注释等）
- 原有解析逻辑只做简单的字符串提取，无容错能力

### 2. 文本退化（重复输出循环）
**症状**：
- 模型生成时陷入重复输出的死循环
- 相同短语或句子不断重复

**根本原因**：
- 采样参数设置不当，缺少重复抑制机制
- 仅使用 `temperature` 和 `top_p`，没有 `top_k` 和 `repetition_penalty`

---

## 解决方案

### 方案 1：鲁棒的 JSON 解析器

**实现位置**：`src/utils/json_fixer.py`

**核心功能**：

1. **提取 JSON 块**
   - 移除 Markdown 代码块标记 (\`\`\`json)
   - 匹配平衡的大括号
   - 从前后说明文字中提取纯 JSON

2. **格式修复**
   - 单引号 → 双引号（使用 `ast.literal_eval` 转换）
   - 移除尾随逗号
   - 移除注释（`//` 和 `#`）

3. **三级尝试机制**
   ```python
   # 尝试 1: 直接解析
   json.loads(text)
   
   # 尝试 2: 提取后解析
   json.loads(extract_json_from_text(text))
   
   # 尝试 3: 修复后解析
   json.loads(fix_json_string(extract_json_from_text(text)))
   ```

**测试结果**：
- 单引号：✓
- Markdown 代码块：✓
- 尾随逗号：✓
- 前后有说明文字：✓
- 注释：✓

**通过率**：5/5（100%）

---

### 方案 2：优化采样参数

**实现位置**：
- `bonsai-mlx-api/api_server.py`（服务端）
- `src/llm/bonsai_client.py`（客户端）
- `src/agents/analysis_agent.py`（Analysis Agent）
- `src/agents/strategy_agent.py`（Strategy Agent）

**新增参数**：

| 参数 | 默认值 | 作用 | Analysis Agent | Strategy Agent |
|------|--------|------|----------------|----------------|
| `temperature` | 0.7 | 控制随机性 | 0.3（确定性） | 0.7（创造性） |
| `top_p` | 0.9 | 核采样阈值 | 0.9 | 0.9 |
| `top_k` | 40 | 候选 token 数量 | 40 | 40 |
| **`repetition_penalty`** | 1.1 | **重复惩罚（>1.0 抑制重复）** | **1.15（强抑制）** | **1.1（适度抑制）** |

**实现要点**：

1. **服务端** (`api_server.py`)
   ```python
   class ChatCompletionRequest(BaseModel):
       top_k: int = Field(default=40, ge=0, le=200)
       repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
   
   def _run_generation(..., top_k: int, repetition_penalty: float):
       sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)
   ```

2. **客户端** (`bonsai_client.py`)
   ```python
   async def generate(
       ...,
       top_k: int = 40,
       repetition_penalty: float = 1.1,
   ):
       payload = {
           "top_k": top_k,
           "repetition_penalty": repetition_penalty,
       }
   ```

3. **Agent 调用**
   ```python
   # Analysis Agent（分析任务需要更确定的输出）
   response = await self.llm_client.generate(
       temperature=0.3,
       top_k=40,
       repetition_penalty=1.15  # 较强的重复惩罚
   )
   
   # Strategy Agent（策略生成需要一定创造性）
   response = await self.llm_client.generate(
       temperature=0.7,
       top_k=40,
       repetition_penalty=1.1  # 适度的重复惩罚
   )
   ```

**注意**：MLX 的 `make_sampler` 不直接支持 `repetition_penalty`，需要在 MLX-LM 层面实现（目前占位，等待 MLX-LM 更新或手动实现 logits processor）。

---

### 方案 3：集成到 Agent

**Analysis Agent**：
```python
from ..utils.json_fixer import parse_json_robust, validate_schema

def _parse_analysis_response(self, response: str) -> Dict[str, Any]:
    # 使用鲁棒的 JSON 解析
    result = parse_json_robust(response, fallback={})
    
    # 验证必需字段
    required_keys = ["window_status", "relationship_stage"]
    if not validate_schema(result, required_keys):
        logger.warning(f"JSON 缺少必需字段: {required_keys}")
        return {}  # 触发降级逻辑
    
    return result
```

**Strategy Agent**：
```python
from ..utils.json_fixer import parse_json_robust, validate_schema

def _parse_strategy_response(self, response: str) -> Dict[str, Any]:
    result = parse_json_robust(response, fallback={})
    
    required_keys = ["strategies"]
    if not validate_schema(result, required_keys):
        logger.warning(f"JSON 缺少必需字段: {required_keys}")
        return {}
    
    return result
```

---

## 测试验证

### 单元测试
```bash
cd /path/to/love-advisor-agent
python3 scripts/test_json_robustness.py
```

**预期输出**：
```
JSON 修复工具: ✓ 通过 (5/5)
Agent 容错性: ✓ 通过
```

### 集成测试

1. **启动 Bonsai 服务**（需要更新后的服务端）
   ```bash
   cd /path/to/bonsai-mlx-api
   ./start_server.sh
   ```

2. **运行完整评估**
   ```bash
   cd /path/to/love-advisor-agent
   ./scripts/run_evaluation.sh
   ```

3. **对比指标**

   | 指标 | 修复前（预期） | 修复后（目标） |
   |------|---------------|---------------|
   | JSON 解析失败率 | ~30-40% | < 5% |
   | 文本退化发生率 | ~10-20% | < 1% |
   | 窗口状态准确率 | N/A | ≥ 70% |
   | 关系阶段准确率 | N/A | ≥ 80% |

---

## 部署清单

### 1. 更新服务端
```bash
cd /path/to/bonsai-mlx-api
# 验证修改
git diff api_server.py
# 重启服务
pkill -f api_server.py
./start_server.sh
```

### 2. 更新客户端
```bash
cd /path/to/love-advisor-agent
# 已修改文件列表
ls -1 src/utils/json_fixer.py \
      src/llm/bonsai_client.py \
      src/agents/analysis_agent.py \
      src/agents/strategy_agent.py
```

### 3. 运行验证
```bash
# 单元测试
python3 scripts/test_json_robustness.py

# 完整评估
./scripts/run_evaluation.sh

# 查看报告
cat data/evaluation/evaluation_report.md
```

---

## 代码可信度

| 修改内容 | 可信度 | 验证状态 |
|----------|--------|----------|
| JSON 修复工具 | 🟢 100% | ✓ 单元测试通过 |
| Agent 集成 | 🟢 100% | ✓ 单元测试通过 |
| 服务端参数 | 🟡 80% | ⚠️ 需重启服务验证 |
| 客户端参数 | 🟢 100% | ✓ 代码审查通过 |
| `repetition_penalty` 实现 | 🔴 0% | ✗ MLX-LM 尚不支持，需手动实现 |

**注意**：`repetition_penalty` 参数在 MLX-LM 的 `make_sampler` 中不存在，需要额外实现 logits processor。当前代码传递了该参数，但服务端不会生效。

---

## 后续优化

### 短期（必做）
1. **实现 repetition_penalty**
   - 在 `_run_generation` 中添加 logits processor
   - 参考 Hugging Face Transformers 的实现
   - 测试验证重复抑制效果

2. **完整评估**
   - 运行完整评估集（96 条样本）
   - 统计生成失败率
   - 对比修复前后的指标变化

### 中期（可选）
1. **Prompt 工程优化**
   - 在 system prompt 中明确要求 "只输出 JSON，不要其他说明"
   - 提供 few-shot 示例
   - 使用结构化输出（如果模型支持）

2. **降级策略增强**
   - 当前降级为规则推理
   - 可增加基于模板的生成
   - 记录降级日志用于后续优化

### 长期（研究方向）
1. **模型微调**
   - 在恋爱咨询场景上微调
   - 提升 JSON 格式遵守率
   - 减少文本退化现象

2. **输出约束**
   - 使用 constrained decoding
   - 强制生成符合 JSON Schema 的输出
   - 参考 guidance、outlines 等库

---

## 参考文档

- [MLX-LM Sampling Utils](https://github.com/ml-explore/mlx-examples/blob/main/llms/mlx_lm/sample_utils.py)
- [Hugging Face Transformers - Repetition Penalty](https://huggingface.co/docs/transformers/main_classes/text_generation#transformers.GenerationConfig.repetition_penalty)
- [Python AST Literal Eval](https://docs.python.org/3/library/ast.html#ast.literal_eval)
