"""
Logging configuration for QRSCM Models
"""
import logging
import sys
import os
from src.config import settings

def setup_logging():
    """Setup logging configuration"""
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    
    # Configure logging with UTF-8 encoding for file handler
    handlers = [
        logging.StreamHandler(sys.stdout)
    ]
    
    # Add file handler with UTF-8 encoding
    try:
        file_handler = logging.FileHandler('logs/app.log', mode='a', encoding='utf-8')
        handlers.append(file_handler)
    except Exception:
        pass 
    
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True  # Override any existing configuration
    )
    
    return logging.getLogger(__name__)

logger = setup_logging()