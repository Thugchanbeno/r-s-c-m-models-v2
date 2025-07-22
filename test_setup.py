"""
Test basic project setup
"""
import sys
import os

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that basic imports work"""
    try:
        from src.config import settings
        print(f"✓ Config loaded - MongoDB: {settings.mongodb_uri}")
        
        from src.utils.logger import logger
        logger.info("✓ Logger working")
        
        import pymongo
        print("✓ PyMongo available")
        
        import torch
        print(f"✓ PyTorch available - Version: {torch.__version__}")
        
        import transformers
        print(f"✓ Transformers available - Version: {transformers.__version__}")
        
        from sentence_transformers import SentenceTransformer
        print("✓ SentenceTransformers available")
        
        import fastapi
        print(f"✓ FastAPI available - Version: {fastapi.__version__}")
        
        print("\n🎉 All basic dependencies are working!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    test_imports()