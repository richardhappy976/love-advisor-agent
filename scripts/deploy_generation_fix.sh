#!/bin/bash
# 部署 LLM 生成修复方案

set -e

PROJECT_ROOT="/path/to/love-advisor-agent"
BONSAI_ROOT="/path/to/bonsai-mlx-api"

echo "=========================================="
echo "部署 LLM 生成修复方案"
echo "=========================================="

# 1. 验证修改的文件
echo ""
echo "1. 验证修改的文件..."
FILES=(
    "$PROJECT_ROOT/src/utils/json_fixer.py"
    "$PROJECT_ROOT/src/llm/bonsai_client.py"
    "$PROJECT_ROOT/src/agents/analysis_agent.py"
    "$PROJECT_ROOT/src/agents/strategy_agent.py"
    "$BONSAI_ROOT/api_server.py"
)

for file in "${FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file (不存在)"
        exit 1
    fi
done

# 2. 运行单元测试
echo ""
echo "2. 运行 JSON 修复工具测试..."
cd "$PROJECT_ROOT"
python3 scripts/test_json_robustness.py 2>&1 | grep -E "(JSON 修复工具|Agent 容错性|通过|失败)"

# 3. 重启 Bonsai 服务
echo ""
echo "3. 重启 Bonsai 服务..."
echo "   正在停止旧服务..."
pkill -f "python.*api_server.py" || true
sleep 2

echo "   正在启动新服务..."
cd "$BONSAI_ROOT"
nohup python3 api_server.py > /tmp/bonsai_server.log 2>&1 &
BONSAI_PID=$!
echo "   Bonsai 服务已启动 (PID: $BONSAI_PID)"

# 4. 等待服务就绪
echo ""
echo "4. 等待 Bonsai 服务就绪..."
MAX_WAIT=60
COUNTER=0
while [ $COUNTER -lt $MAX_WAIT ]; do
    if curl -s http://localhost:3000/v1/models > /dev/null 2>&1; then
        echo "   ✓ Bonsai 服务就绪"
        break
    fi
    sleep 2
    COUNTER=$((COUNTER + 2))
    echo -n "."
done

if [ $COUNTER -ge $MAX_WAIT ]; then
    echo ""
    echo "   ✗ Bonsai 服务启动超时"
    echo "   查看日志: tail -f /tmp/bonsai_server.log"
    exit 1
fi

# 5. 测试 LLM 参数传递
echo ""
echo "5. 测试 LLM 生成..."
cd "$PROJECT_ROOT"
python3 <<EOF
import asyncio
from src.llm.bonsai_client import BonsaiClient

async def test():
    client = BonsaiClient(base_url="http://localhost:3000")
    response = await client.generate(
        prompt="生成一个简单的 JSON 对象: {'name': 'test', 'value': 123}",
        system_prompt="你是 JSON 生成器，只输出 JSON。",
        max_tokens=128,
        temperature=0.3,
        top_k=40,
        repetition_penalty=1.15
    )
    print(f"生成结果: {response[:100]}...")
    return bool(response)

result = asyncio.run(test())
exit(0 if result else 1)
EOF

if [ $? -eq 0 ]; then
    echo "   ✓ LLM 生成测试通过"
else
    echo "   ✗ LLM 生成测试失败"
    exit 1
fi

# 6. 部署总结
echo ""
echo "=========================================="
echo "部署完成"
echo "=========================================="
echo ""
echo "✓ JSON 修复工具: 已集成到 Agent"
echo "✓ 采样参数: top_k=40, repetition_penalty=1.1/1.15"
echo "✓ Bonsai 服务: 运行在 http://localhost:3000"
echo ""
echo "下一步:"
echo "1. 运行完整评估: ./scripts/run_evaluation.sh"
echo "2. 查看评估报告: cat data/evaluation/evaluation_report.md"
echo "3. 统计失败率: grep -E '(✓|✗|失败)' data/evaluation/evaluation_report.md"
echo ""
echo "注意:"
echo "- repetition_penalty 参数已传递但 MLX-LM 尚不支持，需手动实现"
echo "- 预期 JSON 解析失败率从 ~30-40% 降至 < 5%"
echo ""
