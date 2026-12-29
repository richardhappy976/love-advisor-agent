#!/bin/bash
# 一键运行完整评估流程

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "🚀 恋爱军师系统评估流程"
echo "=========================="

# 检查 Bonsai 服务
BONSAI_URL="${BONSAI_URL:-http://localhost:8080}"
echo ""
echo "检查 Bonsai 服务: $BONSAI_URL"
if ! curl -s "$BONSAI_URL/health" > /dev/null 2>&1; then
    echo "❌ Bonsai 服务未启动，请先启动服务"
    echo "   提示：docker-compose up -d"
    exit 1
fi
echo "✅ Bonsai 服务正常"

# 步骤 1：生成评估数据集
echo ""
echo "步骤 1/2: 生成评估数据集"
echo "========================"
if [ ! -f "data/evaluation/dataset.jsonl" ]; then
    echo "正在生成数据集..."
    python3 scripts/generate_evaluation_samples.py \
        --max-samples 80 \
        --bonsai-url "$BONSAI_URL"
else
    echo "数据集已存在，跳过生成"
    echo "（如需重新生成，请删除 data/evaluation/dataset.jsonl）"
fi

# 步骤 2：运行评估
echo ""
echo "步骤 2/2: 运行系统评估"
echo "======================"
python3 scripts/evaluate_system.py \
    --dataset data/evaluation/dataset.jsonl \
    --output data/evaluation/evaluation_report.json \
    --bonsai-url "$BONSAI_URL"

echo ""
echo "✅ 评估完成！"
echo ""
echo "查看报告："
echo "  - JSON: data/evaluation/evaluation_report.json"
echo "  - Markdown: data/evaluation/evaluation_report.md"
