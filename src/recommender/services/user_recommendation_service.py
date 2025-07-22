# user_recommendation_service.py
import logging
from typing import Dict, List, Any, Tuple
from datetime import datetime
from bson.objectid import ObjectId
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from src.recommender.exceptions import ValidationError, ResourceNotFoundError, DatabaseError
from src.core.scoring_utils import calculate_user_availability, calculate_skill_match, calculate_growth_opportunity
from src.utils.explanation_generators import generate_user_recommendation_explanation
from src.core.skill_gap_analyzer import identify_skill_gaps

logger = logging.getLogger(__name__)

class UserRecommendationService:
    def __init__(self, db_client, skill_extractor, feedback_manager):
        self.db = db_client
        self.skill_extractor = skill_extractor
        self.feedback_manager = feedback_manager
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    def get_recommendations(self, project_id: str, limit: int = 10, 
                          diversity_weight: float = 0.1) -> List[Dict[str, Any]]:
        if not isinstance(project_id, str) or not project_id:
            raise ValidationError("Project ID must be a non-empty string")
        if not isinstance(limit, int) or limit <= 0:
            raise ValidationError("Limit must be a positive integer")
            
        try:
            project = self._get_project(project_id)
            users = self._get_available_users()
            
            if not users:
                logger.info("No available users found")
                return []
                
            user_skills_map, user_allocations_map = self._preload_user_data(users)
            
            user_scores = self._score_users_for_project_optimized(
                users, user_skills_map, user_allocations_map, project, project_id
            )
            
            if diversity_weight > 0:
                user_scores = self._apply_diversity_boost(user_scores, diversity_weight)
            
            sorted_recommendations = sorted(
                user_scores, 
                key=lambda x: x["score"], 
                reverse=True
            )
            
            return sorted_recommendations[:limit]
            
        except (ValueError, TypeError) as e:
            logger.error(f"Input validation error: {str(e)}")
            raise ValidationError(f"Invalid input: {str(e)}")
        except Exception as e:
            logger.error(f"Error recommending users for project {project_id}: {str(e)}")
            raise DatabaseError(f"Failed to get user recommendations: {str(e)}")
    
    def get_team_composition_suggestions(self, project_id: str, team_size: int = 5) -> Dict[str, Any]:
        """Suggest optimal team composition with complementary skills"""
        project = self._get_project(project_id)
        required_skills = project.get("requiredSkills", [])
        
        all_recommendations = self.get_recommendations(project_id, limit=50)
        
        if len(all_recommendations) < team_size:
            return {
                "team": all_recommendations,
                "coverage": self._calculate_skill_coverage(all_recommendations, required_skills),
                "message": f"Only {len(all_recommendations)} suitable users found"
            }
        
        # Use greedy algorithm to select diverse team
        selected_team = []
        remaining_users = all_recommendations.copy()
        
        # Start with highest scoring user
        selected_team.append(remaining_users.pop(0))
        
        while len(selected_team) < team_size and remaining_users:
            best_user = None
            best_score = -1
            
            for user in remaining_users:
                # Calculate team diversity score if this user is added
                temp_team = selected_team + [user]
                diversity_score = self._calculate_team_diversity(temp_team)
                coverage_score = self._calculate_skill_coverage(temp_team, required_skills)
                
                combined_score = user["score"] + (diversity_score * 0.3) + (coverage_score * 0.2)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_user = user
            
            if best_user:
                selected_team.append(best_user)
                remaining_users.remove(best_user)
        
        return {
            "team": selected_team,
            "coverage": self._calculate_skill_coverage(selected_team, required_skills),
            "diversity": self._calculate_team_diversity(selected_team),
            "totalScore": sum(user["score"] for user in selected_team)
        }
    
    def _get_project(self, project_id: str) -> Dict:
        try:
            obj_id = ObjectId(project_id)
        except Exception:
            raise ValidationError(f"Invalid project ID format: {project_id}")
            
        project = self.db.projects.find_one({"_id": obj_id})
        if not project:
            raise ResourceNotFoundError(f"Project with ID {project_id} not found")
        
        return project
    
    def _get_available_users(self) -> List[Dict]:
        try:
            users = list(self.db.users.find({"availabilityStatus": "available"}))
            logger.info(f"Found {len(users)} available users")
            return users
        except Exception as e:
            logger.error(f"Error retrieving users: {str(e)}")
            raise DatabaseError(f"Failed to retrieve users: {str(e)}")
    
    def _preload_user_data(self, users: List[Dict]) -> Tuple[Dict[str, List], Dict[str, List]]:
        """Preload all user skills and allocations for efficient processing"""
        user_ids = [user["_id"] for user in users]
        
        # Batch load user skills
        user_skills = list(self.db.userskills.find({"userId": {"$in": user_ids}}))
        user_skills_map = {}
        for skill in user_skills:
            user_id = str(skill["userId"])
            if user_id not in user_skills_map:
                user_skills_map[user_id] = []
            user_skills_map[user_id].append(skill)
        
        # Batch load user allocations
        current_date = datetime.now()
        allocations = list(self.db.allocations.find({
            "userId": {"$in": user_ids},
            "$or": [
                {"endDate": {"$gte": current_date}},
                {"endDate": None}
            ]
        }))
        
        user_allocations_map = {}
        for allocation in allocations:
            user_id = str(allocation["userId"])
            if user_id not in user_allocations_map:
                user_allocations_map[user_id] = []
            user_allocations_map[user_id].append(allocation)
        
        logger.info(f"Preloaded data for {len(user_skills_map)} users with skills, {len(user_allocations_map)} with allocations")
        return user_skills_map, user_allocations_map
    
    def _score_users_for_project_optimized(self, users: List[Dict], user_skills_map: Dict[str, List],
                                         user_allocations_map: Dict[str, List], project: Dict, 
                                         project_id: str) -> List[Dict]:
        skill_similarity = self.skill_extractor.similarity_matrix
        required_skills = project.get("requiredSkills", [])
        user_scores = []
        
        if not required_skills:
            logger.warning(f"Project {project_id} has no required skills")
        
        for user in users:
            try:
                user_id = str(user["_id"])
                user_skill_list = user_skills_map.get(user_id, [])
                user_allocations = user_allocations_map.get(user_id, [])
                
                availability = calculate_user_availability(user_allocations, project)
                
                if availability == 0:
                    logger.debug(f"Skipping user {user_id} due to zero availability")
                    continue
                
                skill_match, skill_confidence = calculate_skill_match(
                    user_skill_list, required_skills, skill_similarity, return_confidence=True
                )
                
                growth_score, growth_confidence = calculate_growth_opportunity(
                    user_skill_list, required_skills, skill_similarity, return_confidence=True
                )
                
                adjusted_weights = self.feedback_manager.get_personalized_weights(user_id, project_id)
                
                total_score = (
                    (skill_match * adjusted_weights["skill_match"]) + 
                    (availability * adjusted_weights["availability"]) + 
                    (growth_score * adjusted_weights["growth_opportunity"])
                )
                
                overall_confidence = (skill_confidence + growth_confidence) / 2
                
                explanation = generate_user_recommendation_explanation(
                    user_skill_list, required_skills, availability, skill_similarity, 
                    self.skill_extractor.skills_list
                )
                
                skill_gaps = identify_skill_gaps(
                    user_skill_list, required_skills, skill_similarity, 
                    self.skill_extractor.skills_list
                )
                
                user_scores.append({
                    "userId": user_id,
                    "name": user.get("name", "Unknown"),
                    "avatarUrl": user.get("avatarUrl"),
                    "title": user.get("title"),
                    "score": round(total_score, 3),
                    "skillMatch": round(skill_match, 3),
                    "availability": round(availability, 3),
                    "growthOpportunity": round(growth_score, 3),
                    "confidence": round(overall_confidence, 3),
                    "explanation": explanation,
                    "skillGaps": skill_gaps
                })
                
            except Exception as e:
                logger.error(f"Error scoring user {user.get('_id', 'unknown')}: {str(e)}")
                continue
        
        return user_scores
    
    def _apply_diversity_boost(self, user_scores: List[Dict], diversity_weight: float) -> List[Dict]:
        """Apply diversity boost to promote varied skill sets"""
        if len(user_scores) < 2:
            return user_scores
        
        # Calculate skill diversity for each user compared to others
        for i, user in enumerate(user_scores):
            diversity_score = 0.0
            user_skills = set()
            
            # Get user's skills
            try:
                user_doc = self.db.userskills.find({"userId": ObjectId(user["userId"])})
                user_skills = set(str(skill["skillId"]) for skill in user_doc)
            except:
                continue
            
            # Compare with other top users
            comparisons = 0
            for j, other_user in enumerate(user_scores[:min(10, len(user_scores))]):
                if i == j:
                    continue
                    
                try:
                    other_user_doc = self.db.userskills.find({"userId": ObjectId(other_user["userId"])})
                    other_skills = set(str(skill["skillId"]) for skill in other_user_doc)
                    
                    # Calculate Jaccard distance (diversity)
                    intersection = len(user_skills & other_skills)
                    union = len(user_skills | other_skills)
                    jaccard_similarity = intersection / union if union > 0 else 0
                    diversity_score += (1 - jaccard_similarity)
                    comparisons += 1
                except:
                    continue
            
            if comparisons > 0:
                diversity_score /= comparisons
                user["score"] += (diversity_score * diversity_weight)
                user["score"] = round(user["score"], 3)
        
        return user_scores
    
    def _calculate_team_diversity(self, team: List[Dict]) -> float:
        """Calculate diversity score for a team"""
        if len(team) < 2:
            return 1.0
        
        skill_sets = []
        for user in team:
            try:
                user_skills = self.db.userskills.find({"userId": ObjectId(user["userId"])})
                skills = set(str(skill["skillId"]) for skill in user_skills)
                skill_sets.append(skills)
            except:
                skill_sets.append(set())
        
        # Calculate average pairwise diversity
        total_diversity = 0.0
        pairs = 0
        
        for i in range(len(skill_sets)):
            for j in range(i + 1, len(skill_sets)):
                intersection = len(skill_sets[i] & skill_sets[j])
                union = len(skill_sets[i] | skill_sets[j])
                jaccard_similarity = intersection / union if union > 0 else 0
                total_diversity += (1 - jaccard_similarity)
                pairs += 1
        
        return total_diversity / pairs if pairs > 0 else 0.0
    
    def _calculate_skill_coverage(self, team: List[Dict], required_skills: List[Dict]) -> float:
        """Calculate how well the team covers required skills"""
        if not required_skills:
            return 1.0
        
        team_skills = set()
        for user in team:
            try:
                user_skills = self.db.userskills.find({"userId": ObjectId(user["userId"])})
                for skill in user_skills:
                    if skill.get("isCurrent", False):
                        team_skills.add(str(skill["skillId"]))
            except:
                continue
        
        required_skill_ids = set(str(skill["skillId"]) for skill in required_skills)
        covered_skills = team_skills & required_skill_ids
        
        return len(covered_skills) / len(required_skill_ids)
