"""
Project Recommendation Service for QRSCM Models
"""
import logging
from typing import Dict, List, Any, Optional
from bson.objectid import ObjectId
import asyncio
from concurrent.futures import ThreadPoolExecutor

from src.recommender.exceptions import ValidationError, ResourceNotFoundError, DatabaseError
from src.core.scoring_utils import calculate_skill_match, calculate_growth_opportunity
from src.utils.explanation_generators import generate_project_recommendation_explanation
from src.core.skill_gap_analyzer import identify_skill_gaps
from src.utils.logger import logger

class ProjectRecommendationService:
    def __init__(self, db_client, skill_extractor, feedback_manager):
        self.db = db_client
        self.skill_extractor = skill_extractor
        self.feedback_manager = feedback_manager
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    def get_recommendations(self, user_id: str, limit: int = 10, 
                          include_confidence: bool = True) -> List[Dict[str, Any]]:
        """Get project recommendations for a user"""
        if not isinstance(user_id, str) or not user_id:
            raise ValidationError("User ID must be a non-empty string")
        if not isinstance(limit, int) or limit <= 0:
            raise ValidationError("Limit must be a positive integer")
        
        try:
            user = self._get_user(user_id)
            user_skills = self._get_user_skills(user_id)
            projects = self._get_active_projects()
            
            if not projects:
                logger.info("No active projects found")
                return []
            
            project_scores = self._score_projects_for_user_optimized(
                user_id, user_skills, projects, include_confidence
            )
            
            sorted_recommendations = sorted(
                project_scores, 
                key=lambda x: x["score"], 
                reverse=True
            )
            
            return sorted_recommendations[:limit]
            
        except (ValueError, TypeError) as e:
            logger.error(f"Input validation error: {str(e)}")
            raise ValidationError(f"Invalid input: {str(e)}")
        except Exception as e:
            logger.error(f"Error recommending projects for user {user_id}: {str(e)}")
            raise DatabaseError(f"Failed to get project recommendations: {str(e)}")
    
    def get_recommendations_batch(self, user_ids: List[str], limit: int = 10) -> Dict[str, List[Dict[str, Any]]]:
        """Get recommendations for multiple users in batch"""
        results = {}
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_user = {
                executor.submit(self.get_recommendations, user_id, limit): user_id 
                for user_id in user_ids
            }
            
            for future in future_to_user:
                user_id = future_to_user[future]
                try:
                    results[user_id] = future.result()
                except Exception as e:
                    logger.error(f"Error getting recommendations for user {user_id}: {e}")
                    results[user_id] = []
                    
        return results
    
    def get_project_diversity_score(self, user_id: str, recommended_projects: List[Dict]) -> float:
        """Calculate diversity score for recommended projects"""
        if len(recommended_projects) < 2:
            return 1.0
            
        categories = []
        skills_sets = []
        
        for project in recommended_projects:
            project_doc = self.db.projects.find_one({"_id": ObjectId(project["projectId"])})
            if project_doc:
                categories.append(project_doc.get("category", "unknown"))
                required_skills = [str(skill["skillId"]) for skill in project_doc.get("requiredSkills", [])]
                skills_sets.append(set(required_skills))
        
        # Category diversity
        unique_categories = len(set(categories))
        category_diversity = unique_categories / len(categories)
        
        # Skill diversity (average Jaccard distance)
        skill_diversity = 0.0
        pairs = 0
        for i in range(len(skills_sets)):
            for j in range(i + 1, len(skills_sets)):
                intersection = len(skills_sets[i] & skills_sets[j])
                union = len(skills_sets[i] | skills_sets[j])
                jaccard_similarity = intersection / union if union > 0 else 0
                skill_diversity += (1 - jaccard_similarity)
                pairs += 1
        
        if pairs > 0:
            skill_diversity /= pairs
        
        return (category_diversity + skill_diversity) / 2
        
    def _get_user(self, user_id: str) -> Dict:
        """Get user by ID"""
        try:
            obj_id = ObjectId(user_id)
        except Exception:
            raise ValidationError(f"Invalid user ID format: {user_id}")
            
        user = self.db.users.find_one({"_id": obj_id})
        if not user:
            raise ResourceNotFoundError(f"User with ID {user_id} not found")
        
        return user
        
    def _get_user_skills(self, user_id: str) -> List[Dict]:
        """Get user skills"""
        try:
            obj_id = ObjectId(user_id)
            user_skills = list(self.db.userskills.find({"userId": obj_id}))
            
            if not user_skills:
                logger.warning(f"User {user_id} has no skills recorded")
            
            return user_skills
        except Exception as e:
            logger.error(f"Error retrieving skills for user {user_id}: {str(e)}")
            raise DatabaseError(f"Failed to retrieve user skills: {str(e)}")
    
    def _get_active_projects(self) -> List[Dict]:
        """Get active projects"""
        try:
            projects = list(self.db.projects.find({
                "status": {"$in": ["Planning", "Active"]}
            }))
            return projects
        except Exception as e:
            logger.error(f"Error retrieving projects: {str(e)}")
            raise DatabaseError(f"Failed to retrieve projects: {str(e)}")
    
    def _score_projects_for_user_optimized(self, user_id: str, user_skills: List[Dict], 
                                         projects: List[Dict], include_confidence: bool) -> List[Dict]:
        """Score projects for user with optimized processing"""
        skill_similarity = self.skill_extractor.similarity_matrix
        project_scores = []
        
        # Pre-compute user skill mapping for efficiency
        user_skill_map = {str(skill["skillId"]): skill for skill in user_skills}
        
        for project in projects:
            try:
                project_id = str(project["_id"])
                required_skills = project.get("requiredSkills", [])
                
                if not required_skills:
                    logger.warning(f"Project {project_id} has no required skills")
                    continue
                
                skill_match, skill_confidence = calculate_skill_match(
                    user_skills, required_skills, skill_similarity, return_confidence=True
                )
                
                growth_score, growth_confidence = calculate_growth_opportunity(
                    user_skills, required_skills, skill_similarity, return_confidence=True
                )
                
                adjusted_weights = self.feedback_manager.get_personalized_weights(user_id, project_id)
                
                total_score = (
                    (skill_match * adjusted_weights["skill_match"]) + 
                    (growth_score * adjusted_weights["growth_opportunity"])
                )
                
                # Calculate overall confidence
                overall_confidence = (skill_confidence + growth_confidence) / 2
                
                explanation = generate_project_recommendation_explanation(
                    user_skills, required_skills, skill_similarity, self.skill_extractor.skills_list
                )
                
                skill_gaps = identify_skill_gaps(
                    user_skills, required_skills, skill_similarity, self.skill_extractor.skills_list
                )
                
                project_score = {
                    "projectId": project_id,
                    "name": project.get("name", "Unnamed Project"),
                    "description": project.get("description", ""),
                    "score": round(total_score, 3),
                    "skillMatch": round(skill_match, 3),
                    "growthOpportunity": round(growth_score, 3),
                    "explanation": explanation,
                    "skillGaps": skill_gaps,
                    "status": project.get("status", "Unknown"),
                    "startDate": project.get("startDate"),
                    "endDate": project.get("endDate")
                }
                
                if include_confidence:
                    project_score["confidence"] = round(overall_confidence, 3)
                    project_score["skillConfidence"] = round(skill_confidence, 3)
                    project_score["growthConfidence"] = round(growth_confidence, 3)
                
                project_scores.append(project_score)
                
            except Exception as e:
                logger.error(f"Error scoring project {project.get('_id', 'unknown')}: {str(e)}")
                continue
        
        return project_scores