"""
CV Entity Extractor for QRSCM Models
Handles comprehensive entity extraction from CV text
"""
import os
import re
import torch
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForTokenClassification
from src.utils.logger import logger

class CVEntityExtractor:
    """
    Specialized entity extractor for CV text that can extract multiple entity types
    including names, emails, phones, skills, experience, education, etc.
    """
    
    def __init__(self, model_base_path: str = "scripts/cv_entity_extraction_model"):
        self.model_base_path = model_base_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.hf_tokenizer = None
        self.hf_model = None
        self.id_to_label = {}
        
        self._load_ner_model()

    def _load_ner_model(self):
        """Load the CV NER model, automatically finding the latest checkpoint."""
        if not os.path.exists(self.model_base_path):
            logger.warning(f"CV model base path does not exist: {self.model_base_path}")
            return

        try:
            checkpoints = [d for d in os.listdir(self.model_base_path) if d.startswith("checkpoint-")]
            if not checkpoints:
                logger.error(f"No checkpoint folders found in {self.model_base_path}")
                return

            latest_checkpoint_folder = max(checkpoints, key=lambda d: int(re.search(r'(\d+)', d).group(1)))
            model_full_path = os.path.join(self.model_base_path, latest_checkpoint_folder)
            logger.info(f"Loading CV model from latest checkpoint: {model_full_path}")

            self.hf_tokenizer = AutoTokenizer.from_pretrained(model_full_path)
            self.hf_model = AutoModelForTokenClassification.from_pretrained(model_full_path)
            
            self.id_to_label = self.hf_model.config.id2label
            
            self.hf_model.eval().to(self.device)
            logger.info(f"CV NER model from {latest_checkpoint_folder} loaded successfully with {len(self.id_to_label)} labels.")
            logger.info(f"Available labels: {list(self.id_to_label.values())}")
        except Exception as e:
            logger.error(f"Error loading CV NER model from {self.model_base_path}: {e}", exc_info=True)

    def _predict_raw_entities(self, text: str) -> List[Dict[str, Any]]:
        """Predict raw entities from CV text."""
        if not self.hf_model or not self.hf_tokenizer:
            logger.error("CV model or tokenizer not loaded")
            return []

        logger.info(f"Predicting CV entities from text: {text[:100]}...")

        # Tokenize the input
        inputs = self.hf_tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=512
        )
        
        # Move to device
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        
        with torch.no_grad():
            outputs = self.hf_model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

        predictions = torch.argmax(logits, dim=2)
        
        # Convert tokens back to words and extract entities
        tokens = self.hf_tokenizer.convert_ids_to_tokens(input_ids[0])
        entities = []
        current_entity = []
        current_label = None
        
        logger.info(f"Processing {len(tokens)} tokens")
        
        for i, (token, pred_id) in enumerate(zip(tokens, predictions[0])):
            # Skip special tokens
            if token in [self.hf_tokenizer.cls_token, self.hf_tokenizer.sep_token, 
                         self.hf_tokenizer.pad_token, self.hf_tokenizer.unk_token]:
                continue
                
            pred_label = self.id_to_label.get(str(pred_id.item()), "O")
            
            if pred_label.startswith("B-"):
                # Start of new entity
                if current_entity:
                    # Save previous entity
                    entity_text = self.hf_tokenizer.convert_tokens_to_string(current_entity)
                    entity_text = entity_text.replace("##", "").strip()
                    if entity_text:
                        entities.append({
                            "text": entity_text,
                            "label": current_label
                        })
                        logger.debug(f"Found entity: {entity_text} ({current_label})")
                
                current_entity = [token]
                current_label = pred_label[2:]  # Remove "B-" prefix
                
            elif pred_label.startswith("I-") and current_label == pred_label[2:]:
                # Continue current entity
                current_entity.append(token)
                
            else:
                # End of entity or "O" label
                if current_entity:
                    entity_text = self.hf_tokenizer.convert_tokens_to_string(current_entity)
                    entity_text = entity_text.replace("##", "").strip()
                    if entity_text:
                        entities.append({
                            "text": entity_text,
                            "label": current_label
                        })
                        logger.debug(f"Found entity: {entity_text} ({current_label})")
                    current_entity = []
                    current_label = None
        
        # Don't forget the last entity
        if current_entity:
            entity_text = self.hf_tokenizer.convert_tokens_to_string(current_entity)
            entity_text = entity_text.replace("##", "").strip()
            if entity_text:
                entities.append({
                    "text": entity_text,
                    "label": current_label
                })
                logger.debug(f"Found entity: {entity_text} ({current_label})")
        
        logger.info(f"Extracted {len(entities)} raw entities from CV")
        return entities

    def extract_entities_from_cv_text(self, text: str) -> Dict[str, Any]:
        """Extract and organize entities from CV text."""
        raw_entities = self._predict_raw_entities(text)
        
        # Group entities by type
        grouped_entities = {
            "personal_info": {},
            "skills": [],
            "experience": [],
            "education": [],
            "other": []
        }
        
        for entity in raw_entities:
            label = entity["label"]
            text_value = entity["text"]
            
            if label == "NAME":
                grouped_entities["personal_info"]["name"] = text_value
            elif label == "EMAIL":
                grouped_entities["personal_info"]["email"] = text_value
            elif label == "PHONE":
                grouped_entities["personal_info"]["phone"] = text_value
            elif label == "TITLE":
                grouped_entities["personal_info"]["title"] = text_value
            elif label == "SKILL":
                grouped_entities["skills"].append({
                    "text": text_value,
                    "confidence": 0.6  
                })
            elif label == "EXPERIENCE":
                grouped_entities["experience"].append({
                    "text": text_value
                })
            elif label == "EDUCATION":
                grouped_entities["education"].append({
                    "text": text_value
                })
            else:
                grouped_entities["other"].append({
                    "text": text_value,
                    "label": label
                })
        
        return grouped_entities

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded CV model."""
        return {
            "model_loaded": bool(self.hf_model),
            "tokenizer_loaded": bool(self.hf_tokenizer),
            "model_path": self.model_base_path,
            "device": self.device,
            "labels": self.id_to_label,
            "num_labels": len(self.id_to_label)
        }