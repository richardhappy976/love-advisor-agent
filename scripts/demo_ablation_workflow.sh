#!/bin/bash
# 消融实验完整演示工作流

set -e

echo "======================================"
echo "消融实验框架演示"
echo "======================================"
echo ""

cd "$(dirname "$0")/.."

echo "📋 步骤 1：查看配置文件"
echo "---"
echo "基础配置："
head -20 configs/ablation/base_config.yaml
echo ""
echo "实验套件示例："
cat configs/ablation/quick_demo.yaml
echo ""

read -p "按 Enter 继续..."
echo ""

echo "======================================"
echo "📊 步骤 2：运行 Mock 演示"
echo "======================================"
echo ""
echo "运行命令: python scripts/demo_ablation_fixed.py"
echo ""

python scripts/demo_ablation_fixed.py

echo ""
read -p "按 Enter 继续..."
echo ""

echo "======================================"
echo "📈 步骤 3：查看生成的结果"
echo "======================================"
echo ""

echo "结果目录结构："
tree -L 3 data/ablation_demo/ 2>/dev/null || find data/ablation_demo/ -type f

echo ""
echo "实验汇总（summary.json）："
cat data/ablation_demo/quick_demo/summary.json | python -m json.tool

echo ""
read -p "按 Enter 继续..."
echo ""

echo "======================================"
echo "📝 步骤 4：生成分析报告"
echo "======================================"
echo ""
echo "运行命令: python scripts/analyze_ablation.py quick_demo --data-dir data/ablation_demo"
echo ""

python scripts/analyze_ablation.py quick_demo --data-dir data/ablation_demo

echo ""
echo "查看分析报告："
cat data/ablation_demo/quick_demo/quick_demo_analysis.md

echo ""
read -p "按 Enter 继续..."
echo ""

echo "======================================"
echo "✅ 演示完成"
echo "======================================"
echo ""
echo "🎯 关键要点："
echo ""
echo "1. 配置驱动"
echo "   - base_config.yaml: 基础配置"
echo "   - <suite>.yaml: 实验套件"
echo "   - 深度合并支持局部覆盖"
echo ""
echo "2. Mock 模式"
echo "   - 1 秒完成"
echo "   - 无需 LLM"
echo "   - 验证框架功能"
echo ""
echo "3. 自动分析"
echo "   - 整体对比表格"
echo "   - 最佳配置识别"
echo "   - Markdown 报告"
echo ""
echo "4. 真实评估"
echo "   - 需启动 Bonsai 服务"
echo "   - python scripts/run_ablation.py <suite>.yaml"
echo "   - 约 2-4 小时（80 样本）"
echo ""
echo "📚 详细文档："
echo "   - ABLATION_GUIDE.md: 使用指南"
echo "   - ABLATION_SUMMARY.md: 实现总结"
echo ""
echo "🚀 下一步："
echo "   1. 查看预定义实验套件: ls configs/ablation/"
echo "   2. 创建自定义实验配置"
echo "   3. 运行真实评估（需 Bonsai）"
echo ""
