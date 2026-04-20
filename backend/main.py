"""
NeuroViz — Backend entry point
Run: python -m backend.main
  or: uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""
import uvicorn
from backend.api.server import app

if __name__ == "__main__":
    uvicorn.run(
        "backend.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
