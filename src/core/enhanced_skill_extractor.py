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

logger = logging.getLogger(__name__)

class EnhancedSkillExtractor:
    def __init__(self, db: Any, model_base_path: str = "models/FINAL_NLP_MODEL",
                 st_model_name: str = 'all-MiniLM-L6-v2', use_redis: bool = False,
                 redis_host: str = "localhost", redis_port: int = 6379):
        self.db = db
        self.model_base_path = model_base_path
        self.hf_tokenizer = None
        self.hf_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache_dir = "model_cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.label_list = ["O", "B-SKILL", "I-SKILL"]
        self.id_to_label = {i: label for i, label in enumerate(self.label_list)}

        self._load_ner_model(model_base_path)
        self._initialize_sentence_transformer(st_model_name)
        self._load_or_compute_similarity_matrix()

    def _load_ner_model(self, model_base_path: str):
        """Load the NER model from the specified checkpoint."""
        best_checkpoint_folder_name = "checkpoint-100"
        model_full_path = os.path.join(model_base_path, best_checkpoint_folder_name)
        
        if not os.path.exists(model_full_path):
            logger.error(f"NER model path does not exist: {model_full_path}")
            return
            
        try:
            self.hf_tokenizer = AutoTokenizer.from_pretrained(model_full_path)
            self.hf_model = AutoModelForTokenClassification.from_pretrained(model_full_path)
            self.hf_model.eval()
            self.hf_model.to(self.device)
            logger.info(f"NER model loaded successfully from {model_full_path} on {self.device}")
            logger.info(f"Available labels: {list(self.id_to_label.values())}")
        except Exception as e:
            logger.error(f"Error loading NER model: {e}")
            self.hf_model = None
            self.hf_tokenizer = None

    def _initialize_sentence_transformer(self, st_model_name: str):
        """Initialize the sentence transformer model."""
        try:
            self.st_model = SentenceTransformer(st_model_name, device=self.device)
            logger.info(f"SentenceTransformer loaded: {st_model_name}")
        except Exception as e:
            logger.error(f"Error loading SentenceTransformer: {e}")
            self.st_model = None

    def _load_or_compute_similarity_matrix(self):
        """Load or compute the skill similarity matrix."""
        cache_path = os.path.join(self.cache_dir, "similarity_matrix.pkl")
        skills_hash_path = os.path.join(self.cache_dir, "skills_hash.txt")
        
        current_skills_hash = self._compute_skills_hash()
        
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
        
        self._compute_skill_similarity_matrix_and_list()
        self._save_similarity_matrix_cache(cache_path, skills_hash_path, current_skills_hash)

    def _compute_skills_hash(self) -> str:
        """Compute hash of current skills for cache validation."""
        try:
            skills_cursor = self.db.skills.find({}, {"_id": 1, "name": 1, "description": 1, "aliases": 1})
            skills_data = list(skills_cursor)
            skills_str = str(sorted(skills_data, key=lambda x: str(x["_id"])))
            return hashlib.md5(skills_str.encode()).hexdigest()
        except Exception as e:
            logger.error(f"Error computing skills hash: {e}")
            return "default_hash"

    def _save_similarity_matrix_cache(self, cache_path: str, hash_path: str, skills_hash: str):
        """Save similarity matrix to cache."""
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

    def _compute_skill_similarity_matrix_and_list(self):
        """Compute enhanced similarity matrix using multiple metrics and contextual information."""
        if not self.st_model:
            logger.error("SentenceTransformer not available")
            self.skills_list = []
            self.similarity_matrix = {}
            return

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

        # Prepare skill texts and metadata
        skill_texts = []
        skill_ids = []
        skill_categories = []
        
        for skill in self.skills_list:
            skill_ids.append(skill["_id"])
            skill_categories.append(skill.get("category", "unknown"))
            
            # Enhanced text preparation
            text_parts = [skill["name"]]
            if skill.get("description"):
                text_parts.append(skill["description"])
            if skill.get("aliases"):
                text_parts.append(" ".join(skill["aliases"]))
                
            skill_texts.append(" ".join(text_parts))

        logger.info(f"Computing embeddings for {len(skill_texts)} skills...")
        
        try:
            # Compute base embeddings
            embeddings = self.st_model.encode(skill_texts, batch_size=32, show_progress_bar=False)
            
            # Compute different similarity metrics
            cosine_sim = cosine_similarity(embeddings)
            
            # Initialize final similarity matrix
            self.similarity_matrix = {}
            n_skills = len(skill_ids)
            
            # Category bonus matrix
            category_bonus = np.zeros((n_skills, n_skills))
            for i in range(n_skills):
                for j in range(n_skills):
                    if skill_categories[i] == skill_categories[j]:
                        category_bonus[i][j] = 0.1  # Bonus for same category
                    elif self._are_related_categories(skill_categories[i], skill_categories[j]):
                        category_bonus[i][j] = 0.05  # Bonus for related categories
            
            # Compute hierarchical relationships
            hierarchy_bonus = np.zeros((n_skills, n_skills))
            for i in range(n_skills):
                for j in range(n_skills):
                    if self._check_skill_hierarchy(self.skills_list[i], self.skills_list[j]):
                        hierarchy_bonus[i][j] = 0.15
            
            # Combine all metrics with weights
            final_similarity = (
                0.7 * cosine_sim +         
                0.2 * category_bonus +       
                0.1 * hierarchy_bonus      
            )
            
            # Normalize and store results
            final_similarity = np.clip(final_similarity, 0, 1)
            
            for i, skill_id_i in enumerate(skill_ids):
                self.similarity_matrix[skill_id_i] = {}
                for j, skill_id_j in enumerate(skill_ids):
                    self.similarity_matrix[skill_id_i][skill_id_j] = float(final_similarity[i, j])
            
            logger.info(f"Enhanced similarity matrix computed for {len(self.similarity_matrix)} skills")
            
        except Exception as e:
            logger.error(f"Error computing enhanced similarity matrix: {e}")
            self.similarity_matrix = {}

    def _are_related_categories(self, cat1: str, cat2: str) -> bool:
        """Check if two categories are related."""
        related_categories = {
            "programming": {"frameworks", "databases", "development"},
            "frontend": {"web", "ui", "javascript"},
            "backend": {"databases", "apis", "servers"},
            "devops": {"cloud", "infrastructure", "deployment"},
        }
        
        cat1 = cat1.lower()
        cat2 = cat2.lower()
        
        for main_cat, related in related_categories.items():
            if cat1 in related and cat2 in related:
                return True
        return False

    def _check_skill_hierarchy(self, skill1: Dict, skill2: Dict) -> bool:
        """Check if skills have a hierarchical relationship."""
        prerequisites = {
            "advanced": {"intermediate", "basic"},
            "intermediate": {"basic"},
            "frameworks": {"programming languages"},
            "specific_tools": {"general_concepts"}
        }
        
        level1 = skill1.get("level", "").lower()
        level2 = skill2.get("level", "").lower()
        cat1 = skill1.get("category", "").lower()
        cat2 = skill2.get("category", "").lower()
        
        # Check level hierarchy
        if level1 in prerequisites and level2 in prerequisites[level1]:
            return True
            
        # Check category hierarchy
        if cat1 in prerequisites and cat2 in prerequisites[cat1]:
            return True
            
        return False

    def _predict_raw_skills_batch(self, texts: List[str], confidence_threshold: float = 0.8) -> List[List[str]]:
        """Predict raw skills from multiple texts."""
        if not self.hf_model or not self.hf_tokenizer:
            logger.warning("Model or tokenizer not loaded for batch prediction")
            return [[] for _ in texts]
        
        self.hf_model.eval()
        all_skills = []
        
        for text in texts:
            skills = self._predict_raw_skills_single(text, confidence_threshold)
            all_skills.append(skills)
            
        return all_skills

    def _predict_raw_skills_single(self, text: str, confidence_threshold: float = 0.8) -> List[str]:
        """Predict raw skills from a single text with detailed logging."""
        if not self.hf_model or not self.hf_tokenizer:
            logger.warning("Model or tokenizer not loaded for single prediction")
            return []

        logger.info(f"Predicting skills from text: {text[:100]}...")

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

        actual_tokens, actual_predictions, actual_probs = [], [], []
        for token, pred_id, prob in zip(tokens, predictions, max_probs):
            if token == self.hf_tokenizer.pad_token:
                break
            if token not in [self.hf_tokenizer.cls_token, self.hf_tokenizer.sep_token]:
                actual_tokens.append(token)
                actual_predictions.append(pred_id)
                actual_probs.append(prob)

        logger.info(f"Processing {len(actual_tokens)} actual tokens")

        # Log sample predictions for debugging
        sample_predictions = []
        for i, (token, pred_id, prob) in enumerate(zip(actual_tokens[:20], actual_predictions[:20], actual_probs[:20])):
            label = self.id_to_label.get(pred_id, "O")
            sample_predictions.append(f"{token}:{label}({prob:.3f})")
        
        logger.info(f"Sample predictions: {sample_predictions}")

        skills_found = []
        current_skill_tokens = []
        current_skill_probs = []

        for token, pred_id, prob in zip(actual_tokens, actual_predictions, actual_probs):
            label = self.id_to_label.get(pred_id, "O")
            
            if label == "B-SKILL" and prob >= confidence_threshold:
                # Save previous skill if exists
                if current_skill_tokens:
                    avg_prob = sum(current_skill_probs) / len(current_skill_probs)
                    if avg_prob >= confidence_threshold:
                        skill_text = self.hf_tokenizer.convert_tokens_to_string(current_skill_tokens)
                        skills_found.append(skill_text)
                        logger.debug(f"Found skill: {skill_text} (avg_prob: {avg_prob:.3f})")
                
                current_skill_tokens = [token]
                current_skill_probs = [prob]
                
            elif label == "I-SKILL" and prob >= confidence_threshold:
                if current_skill_tokens:
                    current_skill_tokens.append(token)
                    current_skill_probs.append(prob)
                    
            else:
                # End of skill or non-skill token
                if current_skill_tokens:
                    avg_prob = sum(current_skill_probs) / len(current_skill_probs)
                    if avg_prob >= confidence_threshold:
                        skill_text = self.hf_tokenizer.convert_tokens_to_string(current_skill_tokens)
                        skills_found.append(skill_text)
                        logger.debug(f"Found skill: {skill_text} (avg_prob: {avg_prob:.3f})")
                current_skill_tokens = []
                current_skill_probs = []

        # Handle last skill
        if current_skill_tokens:
            avg_prob = sum(current_skill_probs) / len(current_skill_probs)
            if avg_prob >= confidence_threshold:
                skill_text = self.hf_tokenizer.convert_tokens_to_string(current_skill_tokens)
                skills_found.append(skill_text)
                logger.debug(f"Found skill: {skill_text} (avg_prob: {avg_prob:.3f})")

        processed_skills = [skill.strip().lower() for skill in skills_found if skill.strip()]
        unique_skills = list(set(processed_skills))
        
        logger.info(f"Extracted {len(unique_skills)} unique skills: {unique_skills}")
        return unique_skills

    def normalize_skill_enhanced(self, skill_name: str, fuzzy_threshold: int = 85) -> Optional[Dict[str, Any]]:
        """Normalize a skill name to its canonical form from the taxonomy."""
        if not self.skills_list or not skill_name:
            logger.debug(f"Cannot normalize skill: skills_list={len(self.skills_list) if self.skills_list else 0}, skill_name='{skill_name}'")
            return None

        processed_skill = skill_name.lower().strip()
        cache_key = self._get_cache_key("normalize", processed_skill)
        cached_result = self._cache_get(cache_key)
        if cached_result:
            logger.debug(f"Using cached normalization for: {processed_skill}")
            return cached_result

        logger.debug(f"Normalizing skill: '{processed_skill}'")

        # Exact match
        for skill in self.skills_list:
            if skill.get("name", "").lower() == processed_skill:
                result = {
                    "id": skill["_id"],
                    "name": skill["name"],
                    "category": skill.get("category"),
                    "confidence": 1.0
                }
                self._cache_set(cache_key, result)
                logger.debug(f"Exact match found: {processed_skill} -> {skill['name']}")
                return result

        # Alias match
        for skill in self.skills_list:
            aliases = skill.get("aliases", [])
            for alias in aliases:
                if alias.lower() == processed_skill:
                    result = {
                        "id": skill["_id"],
                        "name": skill["name"],
                        "category": skill.get("category"),
                        "confidence": 0.95
                    }
                    self._cache_set(cache_key, result)
                    logger.debug(f"Alias match found: {processed_skill} -> {skill['name']} (via alias: {alias})")
                    return result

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
            result = {
                "id": best_match["_id"],
                "name": best_match["name"],
                "category": best_match.get("category"),
                "confidence": best_score / 100.0
            }
            self._cache_set(cache_key, result)
            logger.debug(f"Fuzzy match found: {processed_skill} -> {best_match['name']} (score: {best_score})")
            return result

        logger.debug(f"No match found for skill: '{processed_skill}' (best score: {best_score})")
        return None

    def extract_skills_batch(self, texts: List[str], threshold: float = 0.0, 
                           confidence_threshold: float = 0.8) -> List[List[Dict[str, Any]]]:
        """Extract skills from multiple texts."""
        if not self.hf_model:
            logger.warning("Model not loaded for batch extraction")
            return [[] for _ in texts]
            
        raw_skills_batch = self._predict_raw_skills_batch(texts, confidence_threshold)
        results = []
        
        for raw_skills in raw_skills_batch:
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
                    
            results.append(extracted_skills)
            
        return results

    def extract_skills(self, text: str, threshold: float = 0.0, 
                      confidence_threshold: float = 0.8) -> List[Dict[str, Any]]:
        """Extract skills from a single text."""
        logger.info(f"Extracting skills from text: {text[:100]}... (threshold: {threshold}, confidence: {confidence_threshold})")
        result = self.extract_skills_batch([text], threshold, confidence_threshold)[0]
        logger.info(f"Skill extraction completed: {len(result)} skills found")
        return result

    # DEBUG METHODS
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_loaded": bool(self.hf_model),
            "tokenizer_loaded": bool(self.hf_tokenizer),
            "sentence_transformer_loaded": bool(self.st_model),
            "model_path": f"{self.model_base_path}/checkpoint-100",
            "device": self.device,
            "labels": self.id_to_label,
            "num_skills_in_db": len(self.skills_list) if hasattr(self, 'skills_list') else 0
        }

    def _predict_raw_entities(self, text: str) -> List[Dict[str, Any]]:
        """Convert the existing skill prediction to the expected format for debugging."""
        logger.info(f"Debug: Predicting raw entities from text: {text[:100]}...")
        raw_skills = self._predict_raw_skills_single(text)
        entities = []
        for skill in raw_skills:
            entities.append({
                "text": skill,
                "label": "SKILL"
            })
        logger.info(f"Debug: Found {len(entities)} raw skill entities")
        return entities

    def extract_all_entities(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        """Extract all entities (just skills for this model)."""
        logger.info(f"Debug: Extracting all entities from text: {text[:100]}...")
        raw_entities = self._predict_raw_entities(text)
        
        # Normalize the skills
        normalized_skills = []
        seen_ids = set()
        for entity in raw_entities:
            normalized = self.normalize_skill_enhanced(entity["text"])
            if normalized and normalized["id"] not in seen_ids:
                normalized_skills.append(normalized)
                seen_ids.add(normalized["id"])
        
        result = {
            "SKILL": raw_entities,
            "normalized_skills": normalized_skills
        }
        logger.info(f"Debug: Grouped entities - SKILL: {len(raw_entities)}, normalized: {len(normalized_skills)}")
        return result

    # ADDITIONAL METHODS FROM ORIGINAL

    def get_similar_skills_enhanced(self, skill_id_or_name: str, top_n: int = 5, 
                                  similarity_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """Get similar skills with enhanced similarity scoring."""
        cache_key = self._get_cache_key("similar", f"{skill_id_or_name}_{top_n}_{similarity_threshold}")
        cached_result = self._cache_get(cache_key)
        if cached_result:
            return cached_result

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
        
        self._cache_set(cache_key, similar_skills)
        return similar_skills

    def get_skill_by_id(self, skill_id: str) -> Optional[Dict[str, Any]]:
        """Get skill document by ID."""
        if hasattr(self, 'skills_list'):
            for skill in self.skills_list:
                if skill["_id"] == skill_id:
                    return skill
        return None

    def update_similarity_matrix_incremental(self, new_skills: List[Dict[str, Any]]):
        """Update similarity matrix with new skills."""
        if not self.st_model or not new_skills:
            return
            
        try:
            new_skill_texts = []
            new_skill_ids = []
            
            for skill in new_skills:
                skill["_id"] = str(skill["_id"])
                new_skill_ids.append(skill["_id"])
                text = skill["name"]
                if skill.get("description"):
                    text += ". " + skill["description"]
                if skill.get("aliases"):
                    text += ". " + " ".join(skill["aliases"])
                new_skill_texts.append(text)
            
            # Add to skills list
            self.skills_list.extend(new_skills)
            
            # Compute embeddings for new skills
            new_embeddings = self.st_model.encode(new_skill_texts, show_progress_bar=False)
            
            # Compute embeddings for existing skills (if needed for cross-similarity)
            existing_texts = []
            existing_ids = []
            for skill in self.skills_list[:-len(new_skills)]:  # Exclude the newly added ones
                existing_ids.append(skill["_id"])
                text = skill["name"]
                if skill.get("description"):
                    text += ". " + skill["description"]
                if skill.get("aliases"):
                    text += ". " + " ".join(skill["aliases"])
                existing_texts.append(text)
            
            if existing_texts:
                existing_embeddings = self.st_model.encode(existing_texts, show_progress_bar=False)
                
                # Compute cross-similarities
                cross_similarities = cosine_similarity(new_embeddings, existing_embeddings)
                
                # Update similarity matrix
                for i, new_id in enumerate(new_skill_ids):
                    if new_id not in self.similarity_matrix:
                        self.similarity_matrix[new_id] = {}
                    
                    # Self-similarity
                    self.similarity_matrix[new_id][new_id] = 1.0
                    
                    # Cross-similarities with existing skills
                    for j, existing_id in enumerate(existing_ids):
                        similarity = float(cross_similarities[i, j])
                        self.similarity_matrix[new_id][existing_id] = similarity
                        
                        # Update existing skill's similarity to new skill
                        if existing_id not in self.similarity_matrix:
                            self.similarity_matrix[existing_id] = {}
                        self.similarity_matrix[existing_id][new_id] = similarity
            
            # Compute similarities among new skills
            if len(new_skills) > 1:
                new_cross_similarities = cosine_similarity(new_embeddings)
                for i, id_i in enumerate(new_skill_ids):
                    for j, id_j in enumerate(new_skill_ids):
                        self.similarity_matrix[id_i][id_j] = float(new_cross_similarities[i, j])
            
            logger.info(f"Similarity matrix updated with {len(new_skills)} new skills")
            
        except Exception as e:
            logger.error(f"Error updating similarity matrix: {e}")

    def refine_normalization_from_feedback(self, raw_skill: str, correct_canonical_id: str):
        """Refine skill normalization based on user feedback."""
        try:
            skill_doc = self.get_skill_by_id(correct_canonical_id)
            if skill_doc:
                current_aliases = skill_doc.get("aliases", [])
                if raw_skill.lower() not in [alias.lower() for alias in current_aliases]:
                    current_aliases.append(raw_skill.lower())
                    
                    # Update in database
                    self.db.skills.update_one(
                        {"_id": skill_doc["_id"]},
                        {"$set": {"aliases": current_aliases}}
                    )
                    
                    # Update local cache
                    for skill in self.skills_list:
                        if skill["_id"] == correct_canonical_id:
                            skill["aliases"] = current_aliases
                            break
                    
                    logger.info(f"Added alias '{raw_skill}' to skill '{skill_doc['name']}'")
                    
        except Exception as e:
            logger.error(f"Error refining normalization: {e}")

    def discover_emerging_skills(self, texts: List[str], min_frequency: int = 3) -> List[str]:
        """Discover potential new skills from texts that aren't in the current skill database."""
        all_raw_skills = []
        
        for text in texts:
            raw_skills = self._predict_raw_skills_single(text)
            all_raw_skills.extend(raw_skills)
        
        # Count frequencies
        skill_counts = {}
        for skill in all_raw_skills:
            normalized = self.normalize_skill_enhanced(skill)
            if not normalized:  # This skill couldn't be normalized to existing skills
                skill_counts[skill] = skill_counts.get(skill, 0) + 1
        
        # Return skills that appear frequently but aren't in our database
        emerging_skills = [
            skill for skill, count in skill_counts.items() 
            if count >= min_frequency
        ]
        
        return sorted(emerging_skills, key=lambda x: skill_counts[x], reverse=True)