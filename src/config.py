"""
Configuration management for QRSCM Models
"""
import os
from typing import Optional

class Settings:
    def __init__(self):
        # Database
        self.mongodb_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
        self.mongodb_db = os.getenv("MONGODB_DB", "QhalaRSCM")
        
        # Redis
        self.redis_host = os.getenv("REDIS_HOST", "localhost")
        self.redis_port = int(os.getenv("REDIS_PORT", "6379"))
        self.redis_enabled = os.getenv("REDIS_ENABLED", "false").lower() == "true"
        
        # Models
        self.skill_model_base_path = os.getenv("SKILL_MODEL_BASE_PATH", "models/FINAL_NLP_MODEL")
        self.cv_model_base_path = os.getenv("CV_MODEL_BASE_PATH", "scripts/cv_entity_extraction_model")
        self.sentence_transformer_model = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")
        
        # API
        self.api_host = os.getenv("API_HOST", "0.0.0.0")
        self.api_port = int(os.getenv("API_PORT", "8000"))
        self.debug = os.getenv("DEBUG", "true").lower() == "true"
        
        # Logging
        self.log_level = os.getenv("LOG_LEVEL", "INFO")

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Global settings instance
settings = Settings()