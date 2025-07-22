"""
MongoDB client utilities
"""
import pymongo
from typing import Optional
from src.config import settings
from src.utils.logger import logger

def get_db_client():
    """Get MongoDB client instance"""
    try:
        client = pymongo.MongoClient(settings.mongodb_uri)
        # Test the connection
        client.admin.command('ping')
        logger.info(f"Successfully connected to MongoDB: {settings.mongodb_db}")
        return client
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        raise

def get_database():
    """Get database instance"""
    client = get_db_client()
    return client[settings.mongodb_db]