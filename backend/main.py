"""
服务启动入口

在 rebuild/backend 目录下可直接通过以下任一方式启动：
1. uvicorn main:app --reload --port 8000
2. python main.py
"""

import uvicorn

from app.core.config import get_settings
from app.main import app

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.app_port,
        reload=(settings.app_env == "development"),
    )
