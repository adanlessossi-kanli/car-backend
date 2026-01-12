# main_v2.py
# Entry point for the improved API server

import uvicorn
from config import settings

if __name__ == "__main__":
    uvicorn.run(
        "api_v2:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_level="info"
    )
