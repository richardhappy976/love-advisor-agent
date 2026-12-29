#!/bin/bash
# 恋爱军师 Docker 快速启动脚本

set -e

echo "🐳 恋爱军师 Docker 部署脚本"
echo "================================"

# 检查 Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker 未安装，请先安装 Docker"
    exit 1
fi

# 检查 .env 文件
if [ ! -f .env ]; then
    echo "⚠️  未找到 .env 文件，复制示例配置..."
    cp .env.example .env
    echo "✅ 已创建 .env 文件，请编辑填入 Bonsai API 配置"
    echo "   vi .env"
    exit 1
fi

# 创建必要的目录
mkdir -p user_data models chroma_db logs

# 构建镜像
echo ""
echo "📦 构建 Docker 镜像..."
docker build -t love-advisor:latest .

# 启动容器
echo ""
echo "🚀 启动容器..."
docker-compose up -d

# 等待服务启动
echo ""
echo "⏳ 等待服务启动（预计 30-60 秒）..."
sleep 10

# 检查健康状态
for i in {1..12}; do
    if curl -s http://localhost:7860 > /dev/null 2>&1; then
        echo ""
        echo "✅ 服务启动成功！"
        echo ""
        echo "📍 访问地址:"
        echo "   - Gradio UI: http://localhost:7860"
        echo "   - 健康检查: http://localhost:7860/health"
        echo ""
        echo "📝 查看日志:"
        echo "   docker-compose logs -f love-advisor"
        echo ""
        echo "🛑 停止服务:"
        echo "   docker-compose down"
        exit 0
    fi
    sleep 5
    echo -n "."
done

echo ""
echo "⚠️  服务可能未正常启动，请检查日志:"
echo "   docker-compose logs love-advisor"
