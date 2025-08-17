"""
Entity Extraction Service for CV processing
"""
from typing import Dict, Any
from src.core.cv_entity_extractor import CVEntityExtractor
from src.utils.logger import logger

class EntityExtractionService:
    """Service for extracting entities from CV text using the specialized CV model."""
    
    def __init__(self, cv_model_path: str = "scripts/cv_entity_extraction_model"):
        self.cv_extractor = CVEntityExtractor(cv_model_path)
        logger.info("EntityExtractionService initialized with CV model")
    
    def extract_entities_from_cv_text(self, text: str) -> Dict[str, Any]:
        """Extract entities from CV text."""
        try:
            return self.cv_extractor.extract_entities_from_cv_text(text)
        except Exception as e:
            logger.error(f"Error extracting entities from CV text: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get CV model information."""
        return self.cv_extractor.get_model_info()