#!/usr/bin/env python
"""启动 Gradio Web UI"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 配置日志
from src.monitoring.logger import setup_logging
from src.utils.settings import get_settings
log_level = os.getenv("LOG_LEVEL", "INFO")
log_file = os.getenv("LOG_FILE", "logs/love-advisor.log")
setup_logging(log_level=log_level, log_file=log_file)

from src.ui.app import demo

if __name__ == "__main__":
    print("🚀 启动恋爱军师 Web UI...")
    ui_host = os.getenv("UI_HOST", get_settings().ui_host)
    ui_port = int(os.getenv("UI_PORT", str(get_settings().ui_port)))
    print(f"📍 访问地址: http://{ui_host}:{ui_port}")
    print(f"📝 日志级别: {log_level}")
    print(f"📄 日志文件: {log_file}")
    print("💡 首次加载模型需要 10-30 秒")
    print("-" * 50)

    demo.launch(
        server_name=ui_host,
        server_port=ui_port,
        share=False
    )
