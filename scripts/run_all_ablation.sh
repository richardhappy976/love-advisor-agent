#!/bin/bash
# 一键运行所有消融实验并生成分析报告

set -e

echo "======================================"
echo "消融实验自动化运行"
echo "======================================"
echo ""

# 切换到项目根目录
cd "$(dirname "$0")/.."

# 实验套件列表
SUITES=(
    "retrieval_ablation"
    "parameter_ablation"
    "agent_ablation"
)

# 检查本地推理服务
echo "检查本地推理服务..."
if ! curl -s http://localhost:8080/v1/models > /dev/null 2>&1; then
    echo "❌ 本地推理服务未运行"
    echo "请先启动: cd /path/to/bonsai-mlx-api && ./start_server.sh"
    exit 1
fi
echo "✅ 本地推理服务正常"
echo ""

# 运行每个实验套件
for suite in "${SUITES[@]}"; do
    echo "======================================"
    echo "运行实验套件: $suite"
    echo "======================================"

    python scripts/run_ablation.py "$suite.yaml"

    if [ $? -eq 0 ]; then
        echo "✅ $suite 完成"

        # 生成分析报告
        echo "生成分析报告..."
        python scripts/analyze_ablation.py "$suite"
        echo ""
    else
        echo "❌ $suite 失败"
        echo ""
    fi
done

echo "======================================"
echo "所有实验完成"
echo "======================================"
echo ""
echo "查看结果:"
echo "  - 原始数据: data/ablation/"
echo "  - 分析报告: data/ablation/*/analysis.md"
echo ""
