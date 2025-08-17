import uvicorn
from src.api.main import app
from src.config import settings
from src.utils.logger import logger

if __name__ == "__main__":
    logger.info(f"Starting Uvicorn server on {settings.api_host}:{settings.api_port}")
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )