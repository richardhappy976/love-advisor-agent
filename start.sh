#!/bin/bash

# 恋爱军师启动脚本

echo "=================================="
echo "  恋爱军师 AI 咨询系统"
echo "=================================="
echo ""

# 检查 Bonsai API
echo "检查 Bonsai API..."
if curl -s http://127.0.0.1:8080/health > /dev/null 2>&1; then
    echo "✓ Bonsai API 运行正常"
else
    echo "✗ Bonsai API 未运行"
    echo "  请先启动 Bonsai API 服务"
    exit 1
fi

# 检查依赖
echo ""
echo "检查依赖..."
python -c "import fastapi, sentence_transformers, chromadb" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "✓ 依赖检查通过"
else
    echo "✗ 缺少依赖，正在安装..."
    pip install -q -r requirements.txt
fi

# 检查索引
echo ""
echo "检查向量库..."
if [ -f "data/vectorstore/bm25_index.pkl" ]; then
    echo "✓ 向量库已构建"
else
    echo "✗ 向量库未构建"
    echo "  正在构建索引（首次需要几分钟）..."
    python scripts/build_vectorstore.py
fi

# 启动服务
echo ""
echo "=================================="
echo "启动服务..."
echo "=================================="
echo ""

# 停止旧进程
pkill -f "python -m src.api.server" 2>/dev/null
sleep 1

# 启动新进程
python -m src.api.server > logs/server.log 2>&1 &
PID=$!

sleep 3

# 检查是否启动成功
if curl -s http://127.0.0.1:8000/health > /dev/null 2>&1; then
    echo "✓ 服务启动成功！"
    echo ""
    echo "=================================="
    echo "  访问方式"
    echo "=================================="
    echo ""
    echo "🌐 Web UI:  http://127.0.0.1:8000"
    echo "📡 API:     http://127.0.0.1:8000/api/v1/consult"
    echo "📚 文档:    http://127.0.0.1:8000/docs"
    echo ""
    echo "进程 PID: $PID"
    echo "日志文件: logs/server.log"
    echo ""
    echo "按 Ctrl+C 停止服务"
    echo "=================================="

    # 等待用户中断
    tail -f logs/server.log
else
    echo "✗ 服务启动失败"
    echo "  查看日志: tail -f logs/server.log"
    exit 1
fi
