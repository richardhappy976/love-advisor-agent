#!/bin/bash
# 快速测试评估系统（使用 5 条测试样本）

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "🧪 测试评估系统"
echo "================"

# 检查测试数据集
if [ ! -f "data/evaluation/test_samples.jsonl" ]; then
    echo "❌ 测试数据集不存在"
    exit 1
fi

echo "✅ 测试数据集：5 条样本"

# 检查 Bonsai 服务
BONSAI_URL="${BONSAI_URL:-http://localhost:3000}"
echo ""
echo "检查 Bonsai 服务: $BONSAI_URL"
if ! curl -s "$BONSAI_URL/health" > /dev/null 2>&1; then
    echo "❌ Bonsai 服务未启动"
    echo "   本测试将使用 mock 数据跳过 LLM 调用"
    echo ""
fi

# 运行测试评估
echo "运行评估..."
python3 scripts/evaluate_system.py \
    --dataset data/evaluation/test_samples.jsonl \
    --output data/evaluation/test_report.json \
    --bonsai-url "$BONSAI_URL"

echo ""
echo "✅ 测试完成！"
echo ""
echo "查看报告："
echo "  - JSON: data/evaluation/test_report.json"
echo "  - Markdown: data/evaluation/test_report.md"
