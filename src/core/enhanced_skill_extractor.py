"""
Enhanced Skill Extractor for QRSCM Models
Handles NLP-based skill extraction and similarity computation
"""
import os
import pickle
import logging
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime, timedelta

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from fuzzywuzzy import fuzz
import hashlib

from src.config import settings
from src.utils.logger import logger

class EnhancedSkillExtractor:
    def __init__(self, db: Any, model_base_path: Optional[str] = None,
                 st_model_name: str = 'all-MiniLM-L6-v2', use_redis: bool = False,
                 redis_host: str = "localhost", redis_port: int = 6379):
        """
        Initialize the Enhanced Skill Extractor
        
        Args:
            db: Database instance
            model_base_path: Path to the NER model
            st_model_name: Sentence transformer model name
            use_redis: Whether to use Redis for caching
            redis_host: Redis host
            redis_port: Redis port
        """
        self.db = db
        self.hf_tokenizer = None
        self.hf_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache_dir = "model_cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Redis setup (optional)
        self.redis_client = None
        if use_redis:
            try:
                import redis
                self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
                self.redis_client.ping()
                logger.info("Redis connection established")
            except Exception as e:
                logger.warning(f"Redis connection failed: {e}. Falling back to memory cache.")
                self.redis_client = None

        self.label_list = ["O", "B-SKILL", "I-SKILL"]
        self.id_to_label = {i: label for i, label in enumerate(self.label_list)}

        # Initialize components
        model_path = model_base_path or settings.model_base_path
        self._load_ner_model(model_path)
        self._initialize_sentence_transformer(st_model_name)
        self._load_or_compute_similarity_matrix()

    def _load_ner_model(self, model_base_path: str):
        """Load the NER model for skill extraction"""
        best_checkpoint_folder_name = "checkpoint-100"
        model_full_path = os.path.join(model_base_path, best_checkpoint_folder_name)
        
        if not os.path.exists(model_full_path):
            logger.warning(f"NER model path does not exist: {model_full_path}")
            logger.info("Skill extraction will work with reduced functionality")
            return
            
        try:
            self.hf_tokenizer = AutoTokenizer.from_pretrained(model_full_path)
            self.hf_model = AutoModelForTokenClassification.from_pretrained(model_full_path)
            self.hf_model.eval()
            self.hf_model.to(self.device)
            logger.info(f"NER model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Error loading NER model: {e}")
            self.hf_model = None
            self.hf_tokenizer = None

    def _initialize_sentence_transformer(self, st_model_name: str):
        """Initialize the sentence transformer model"""
        try:
            self.st_model = SentenceTransformer(st_model_name, device=self.device)
            logger.info(f"SentenceTransformer loaded: {st_model_name}")
        except Exception as e:
            logger.error(f"Error loading SentenceTransformer: {e}")
            self.st_model = None

    def _load_or_compute_similarity_matrix(self):
        """Load or compute the skill similarity matrix"""
        cache_path = os.path.join(self.cache_dir, "similarity_matrix.pkl")
        skills_hash_path = os.path.join(self.cache_dir, "skills_hash.txt")
        
        current_skills_hash = self._compute_skills_hash()
        
        # Try to load cached matrix
        if (os.path.exists(cache_path) and os.path.exists(skills_hash_path)):
            try:
                with open(skills_hash_path, 'r') as f:
                    cached_hash = f.read().strip()
                
                if cached_hash == current_skills_hash:
                    with open(cache_path, 'rb') as f:
                        cached_data = pickle.load(f)
                        self.skills_list = cached_data['skills_list']
                        self.similarity_matrix = cached_data['similarity_matrix']
                        logger.info(f"Loaded cached similarity matrix for {len(self.skills_list)} skills")
                        return
            except Exception as e:
                logger.warning(f"Error loading cached similarity matrix: {e}")
        
        # Compute new matrix
        self._compute_skill_similarity_matrix_and_list()
        self._save_similarity_matrix_cache(cache_path, skills_hash_path, current_skills_hash)

    def _compute_skills_hash(self) -> str:
        """Compute hash of current skills for cache validation"""
        try:
            skills_cursor = self.db.skills.find({}, {"_id": 1, "name": 1, "description": 1, "aliases": 1})
            skills_data = list(skills_cursor)
            skills_str = str(sorted(skills_data, key=lambda x: str(x["_id"])))
            return hashlib.md5(skills_str.encode()).hexdigest()
        except Exception as e:
            logger.error(f"Error computing skills hash: {e}")
            return "default_hash"

    def _compute_skill_similarity_matrix_and_list(self):
        """Compute the skill similarity matrix using sentence transformers"""
        if not self.st_model:
            logger.error("SentenceTransformer not available for similarity computation")
            self.skills_list = []
            self.similarity_matrix = {}
            return

        try:
            # Fetch skills from database
            skills_cursor = self.db.skills.find({}, {
                "_id": 1, "name": 1, "description": 1, 
                "category": 1, "aliases": 1, "level": 1
            })
            self.skills_list = [dict(skill, _id=str(skill["_id"])) for skill in skills_cursor]
            
            if not self.skills_list:
                logger.warning("No skills found in database")
                self.similarity_matrix = {}
                return

            # Prepare skill texts
            skill_texts = []
            skill_ids = []
            
            for skill in self.skills_list:
                skill_ids.append(skill["_id"])
                
                # Enhanced text preparation
                text_parts = [skill["name"]]
                if skill.get("description"):
                    text_parts.append(skill["description"])
                if skill.get("aliases"):
                    text_parts.append(" ".join(skill["aliases"]))
                    
                skill_texts.append(" ".join(text_parts))

            logger.info(f"Computing embeddings for {len(skill_texts)} skills...")
            
            # Compute embeddings
            embeddings = self.st_model.encode(skill_texts, batch_size=32, show_progress_bar=False)
            
            # Compute cosine similarity
            cosine_sim = cosine_similarity(embeddings)
            
            # Store in dictionary format
            self.similarity_matrix = {}
            for i, skill_id_i in enumerate(skill_ids):
                self.similarity_matrix[skill_id_i] = {}
                for j, skill_id_j in enumerate(skill_ids):
                    self.similarity_matrix[skill_id_i][skill_id_j] = float(cosine_sim[i, j])
            
            logger.info(f"Similarity matrix computed for {len(self.similarity_matrix)} skills")
            
        except Exception as e:
            logger.error(f"Error computing similarity matrix: {e}")
            self.similarity_matrix = {}

    def _save_similarity_matrix_cache(self, cache_path: str, hash_path: str, skills_hash: str):
        """Save similarity matrix to cache"""
        try:
            cache_data = {
                'skills_list': self.skills_list,
                'similarity_matrix': self.similarity_matrix
            }
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_data, f)
            
            with open(hash_path, 'w') as f:
                f.write(skills_hash)
                
            logger.info("Similarity matrix cached successfully")
        except Exception as e:
            logger.error(f"Error caching similarity matrix: {e}")

    def extract_skills(self, text: str, threshold: float = 0.0, 
                      confidence_threshold: float = 0.8) -> List[Dict[str, Any]]:
        """
        Extract skills from text
        
        Args:
            text: Input text to extract skills from
            threshold: Minimum similarity threshold
            confidence_threshold: Minimum confidence for NER predictions
            
        Returns:
            List of extracted skills with metadata
        """
        if not text or not text.strip():
            return []
            
        # If NER model is not available, return empty list
        if not self.hf_model or not self.hf_tokenizer:
            logger.warning("NER model not available, cannot extract skills")
            return []
            
        try:
            raw_skills = self._predict_raw_skills_single(text, confidence_threshold)
            extracted_skills = []
            seen_ids = set()
            
            for raw_skill in raw_skills:
                normalized = self.normalize_skill_enhanced(raw_skill)
                if (normalized and 
                    normalized.get("confidence", 0.0) >= threshold and 
                    normalized["id"] not in seen_ids):
                    
                    extracted_skills.append({
                        "id": normalized["id"],
                        "name": normalized["name"],
                        "category": normalized.get("category"),
                        "similarity": normalized.get("confidence", 1.0)
                    })
                    seen_ids.add(normalized["id"])
                    
            return extracted_skills
            
        except Exception as e:
            logger.error(f"Error extracting skills: {e}")
            return []

    def _predict_raw_skills_single(self, text: str, confidence_threshold: float = 0.8) -> List[str]:
        """Predict raw skills from text using NER model"""
        if not self.hf_model or not self.hf_tokenizer:
            return []

        try:
            encoding = self.hf_tokenizer(
                text, return_tensors="pt", truncation=True, 
                padding="max_length", max_length=512
            )
            
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.hf_model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1).squeeze().tolist()
                max_probs = torch.max(probabilities, dim=-1).values.squeeze().tolist()

            tokens = self.hf_tokenizer.convert_ids_to_tokens(input_ids.squeeze().tolist())
            
            if isinstance(predictions, int):
                predictions = [predictions]
                max_probs = [max_probs]

            # Extract skills from predictions
            skills_found = []
            current_skill_tokens = []
            current_skill_probs = []

            for token, pred_id, prob in zip(tokens, predictions, max_probs):
                if token == self.hf_tokenizer.pad_token:
                    break
                if token in [self.hf_tokenizer.cls_token, self.hf_tokenizer.sep_token]:
                    continue
                    
                label = self.id_to_label.get(pred_id, "O")
                
                if label == "B-SKILL" and prob >= confidence_threshold:
                    if current_skill_tokens:
                        avg_prob = sum(current_skill_probs) / len(current_skill_probs)
                        if avg_prob >= confidence_threshold:
                            skill_text = self.hf_tokenizer.convert_tokens_to_string(current_skill_tokens)
                            skills_found.append(skill_text)
                    current_skill_tokens = [token]
                    current_skill_probs = [prob]
                    
                elif label == "I-SKILL" and prob >= confidence_threshold:
                    if current_skill_tokens:
                        current_skill_tokens.append(token)
                        current_skill_probs.append(prob)
                        
                else:
                    if current_skill_tokens:
                        avg_prob = sum(current_skill_probs) / len(current_skill_probs)
                        if avg_prob >= confidence_threshold:
                            skill_text = self.hf_tokenizer.convert_tokens_to_string(current_skill_tokens)
                            skills_found.append(skill_text)
                    current_skill_tokens = []
                    current_skill_probs = []

            # Handle final skill
            if current_skill_tokens:
                avg_prob = sum(current_skill_probs) / len(current_skill_probs)
                if avg_prob >= confidence_threshold:
                    skill_text = self.hf_tokenizer.convert_tokens_to_string(current_skill_tokens)
                    skills_found.append(skill_text)

            processed_skills = [skill.strip().lower() for skill in skills_found if skill.strip()]
            return list(set(processed_skills))
            
        except Exception as e:
            logger.error(f"Error in NER prediction: {e}")
            return []

    def normalize_skill_enhanced(self, skill_name: str, fuzzy_threshold: int = 85) -> Optional[Dict[str, Any]]:
        """Normalize a skill name to canonical form"""
        if not self.skills_list or not skill_name:
            return None

        processed_skill = skill_name.lower().strip()

        # Exact match
        for skill in self.skills_list:
            if skill.get("name", "").lower() == processed_skill:
                return {
                    "id": skill["_id"],
                    "name": skill["name"],
                    "category": skill.get("category"),
                    "confidence": 1.0
                }

        # Alias match
        for skill in self.skills_list:
            aliases = skill.get("aliases", [])
            for alias in aliases:
                if alias.lower() == processed_skill:
                    return {
                        "id": skill["_id"],
                        "name": skill["name"],
                        "category": skill.get("category"),
                        "confidence": 0.95
                    }

        # Fuzzy match
        best_match = None
        best_score = 0
        
        for skill in self.skills_list:
            # Check name
            score = fuzz.ratio(processed_skill, skill.get("name", "").lower())
            if score > best_score and score >= fuzzy_threshold:
                best_score = score
                best_match = skill
                
            # Check aliases
            for alias in skill.get("aliases", []):
                score = fuzz.ratio(processed_skill, alias.lower())
                if score > best_score and score >= fuzzy_threshold:
                    best_score = score
                    best_match = skill

        if best_match:
            return {
                "id": best_match["_id"],
                "name": best_match["name"],
                "category": best_match.get("category"),
                "confidence": best_score / 100.0
            }

        return None

    def get_skill_by_id(self, skill_id: str) -> Optional[Dict[str, Any]]:
        """Get skill by ID"""
        for skill in self.skills_list:
            if skill["_id"] == skill_id:
                return skill
        return None

    def get_similar_skills_enhanced(self, skill_id_or_name: str, top_n: int = 5, 
                                  similarity_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """Get similar skills for a given skill"""
        if not self.similarity_matrix or not self.skills_list:
            return []
        
        skill_id = None
        skill_doc = self.get_skill_by_id(skill_id_or_name)
        if skill_doc:
            skill_id = skill_doc["_id"]
        else:
            normalized = self.normalize_skill_enhanced(skill_id_or_name.lower().strip())
            if normalized:
                skill_id = normalized["id"]
        
        if not skill_id or skill_id not in self.similarity_matrix:
            return []

        similarities = self.similarity_matrix[skill_id]
        sorted_similarities = sorted(
            [(other_id, score) for other_id, score in similarities.items() 
             if other_id != skill_id and score >= similarity_threshold],
            key=lambda x: x[1], reverse=True
        )
        
        similar_skills = []
        for other_id, score in sorted_similarities[:top_n]:
            skill_doc = self.get_skill_by_id(other_id)
            if skill_doc:
                similar_skills.append({
                    "id": skill_doc["_id"],
                    "name": skill_doc["name"],
                    "category": skill_doc.get("category"),
                    "similarity": round(float(score), 4)
                })
        
        return similar_skills