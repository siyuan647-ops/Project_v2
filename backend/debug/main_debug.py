"""Debug entry point for LangGraph multi-agent system.

This module provides a debug server with full execution tracing.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from debug.routers.debug_analyze import router as debug_analyze_router

app = FastAPI(
    title=f"{settings.APP_TITLE} - Debug Mode",
    description="Debug server with full LangGraph execution tracing",
    version="2.0.0-debug"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all in debug mode
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include debug routers
app.include_router(debug_analyze_router)


@app.get("/debug/health")
async def debug_health():
    """Health check for debug server."""
    return {
        "status": "debug_mode",
        "features": [
            "full_execution_tracing",
            "mcp_tool_call_logging",
            "node_execution_timing",
            "streaming_trace_events"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "debug.main_debug:app",
        host="0.0.0.0",
        port=8001,  # Different port from main app
        reload=True,
        log_level="debug"
    )
