#!/usr/bin/env python3
"""一键启动调试环境 - 同时启动生产服务和调试服务."""

import subprocess
import sys
import time
import webbrowser
from pathlib import Path

def main():
    """Start debug environment."""
    backend_dir = Path(__file__).parent

    print("=" * 60)
    print("启动调试环境")
    print("=" * 60)

    # 检查PostgreSQL
    print("\n1. 检查 PostgreSQL...")
    import asyncio
    import asyncpg

    async def check_pg():
        try:
            conn = await asyncpg.connect(
                host="localhost",
                port=5432,
                database="financial_platform",
                user="finapp",
                password="finapp_secret"
            )
            await conn.close()
            return True
        except Exception as e:
            return e

    result = asyncio.run(check_pg())
    if result is True:
        print("   PostgreSQL 连接正常")
    else:
        print(f"   警告: 无法连接PostgreSQL: {result}")
        print("   请确保Docker PostgreSQL已启动")
        return 1

    # 启动调试后端
    print("\n2. 启动调试后端 (端口 8001)...")
    debug_backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "debug.main_debug:app", "--port", "8001", "--reload"],
        cwd=backend_dir,
        creationflags=subprocess.CREATE_NEW_CONSOLE
    )

    time.sleep(3)

    # 启动前端服务器
    print("\n3. 启动调试前端 (端口 8081)...")
    frontend_dir = backend_dir / "debug" / "frontend"
    frontend_server = subprocess.Popen(
        [sys.executable, "-m", "http.server", "8081"],
        cwd=frontend_dir,
        creationflags=subprocess.CREATE_NEW_CONSOLE
    )

    time.sleep(2)

    # 打开浏览器
    print("\n4. 打开调试控制台...")
    webbrowser.open("http://localhost:8081")

    print("\n" + "=" * 60)
    print("调试环境已启动!")
    print("=" * 60)
    print("调试控制台: http://localhost:8081")
    print("调试API:    http://localhost:8001/api/debug/trace")
    print("\n按 Ctrl+C 停止")
    print("=" * 60)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n正在停止服务...")
        debug_backend.terminate()
        frontend_server.terminate()
        print("已停止")

    return 0

if __name__ == "__main__":
    sys.exit(main())
