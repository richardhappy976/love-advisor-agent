#!/bin/bash
# 验证安装并启动 Gradio UI

set -e

echo "===================================="
echo "恋爱军师 Web UI - 安装验证与启动"
echo "===================================="
echo

# 1. 检查 Gradio
echo "📦 检查 Gradio 安装..."
if python3 -c "import gradio" 2>/dev/null; then
    VERSION=$(python3 -c "import gradio; print(gradio.__version__)")
    echo "✅ Gradio $VERSION 已安装"
else
    echo "❌ Gradio 未安装"
    echo "正在安装..."
    pip install gradio==4.44.0
fi

echo

# 2. 检查 Bonsai 服务
echo "🔍 检查 Bonsai LLM 服务..."
if curl -s http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "✅ Bonsai 服务正在运行 (http://127.0.0.1:8080)"
else
    echo "⚠️  Bonsai 服务未启动"
    echo "   请先启动: cd /path/to/bonsai-mlx-api && ./start_server.sh"
    echo "   继续运行 UI（分析功能将失败）..."
fi

echo

# 3. 检查知识库索引
echo "🗂️  检查知识库索引..."
if [ -d "data/vectorstore" ] && [ -f "data/vectorstore/bm25_index.pkl" ]; then
    echo "✅ 知识库索引已构建"
else
    echo "⚠️  知识库索引未找到"
    echo "   请先构建: python scripts/build_vectorstore.py"
    echo "   继续运行 UI（检索功能将失败）..."
fi

echo

# 4. 测试导入
echo "🧪 测试模块导入..."
if python3 -c "
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.ui.app import demo
print('✅ 模块导入成功')
" 2>&1; then
    echo "✅ 所有模块导入正常"
else
    echo "❌ 模块导入失败"
    exit 1
fi

echo
echo "===================================="
echo "🚀 启动 Gradio Web UI"
echo "===================================="
echo "访问地址: http://localhost:7860"
echo "按 Ctrl+C 停止服务"
echo "------------------------------------"
echo

# 5. 启动服务
python run_ui.py
