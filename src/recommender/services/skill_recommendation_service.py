"""
Skill Recommendation Service for QRSCM Models
"""
import logging
from typing import Dict, List, Any, Optional
from bson.objectid import ObjectId
from collections import defaultdict

from src.recommender.exceptions import ValidationError, ResourceNotFoundError, DatabaseError
from src.core.skill_gap_analyzer import recommend_skills_for_user
from src.utils.logger import logger

class SkillRecommendationService:
    def __init__(self, db_client, skill_extractor):
        self.db = db_client
        self.skill_extractor = skill_extractor
    
    def get_recommendations(self, user_id: str, limit: int = 5, 
                          strategy: str = "balanced") -> List[Dict[str, Any]]:
        """Get skill recommendations for a user"""
        if not isinstance(user_id, str) or not user_id:
            raise ValidationError("User ID must be a non-empty string")
        if not isinstance(limit, int) or limit <= 0:
            raise ValidationError("Limit must be a positive integer")
        if strategy not in ["balanced", "demand", "growth", "complementary"]:
            raise ValidationError("Strategy must be 'balanced', 'demand', 'growth', or 'complementary'")
        
        try:
            user = self._get_user(user_id)
            user_skills = self._get_user_skills(user_id)
            active_projects = self._get_active_projects()
            
            skill_recommendations = recommend_skills_for_user(
                user_skills, self.skill_extractor, active_projects, strategy=strategy
            )
            
            # Add learning path and prerequisites
            enhanced_recommendations = self._enhance_with_learning_paths(
                skill_recommendations[:limit], user_skills
            )
            
            return enhanced_recommendations
            
        except (ValueError, TypeError) as e:
            logger.error(f"Input validation error: {str(e)}")
            raise ValidationError(f"Invalid input: {str(e)}")
        except Exception as e:
            logger.error(f"Error recommending skills for user {user_id}: {str(e)}")
            raise DatabaseError(f"Failed to get skill recommendations: {str(e)}")
    
    def get_career_path_recommendations(self, user_id: str, target_role: str) -> Dict[str, Any]:
        """Recommend skills for a specific career path"""
        try:
            user_skills = self._get_user_skills(user_id)
            
            # Get skills commonly required for target role
            role_skills = self._get_role_skill_requirements(target_role)
            
            if not role_skills:
                return {
                    "targetRole": target_role,
                    "recommendations": [],
                    "message": "No skill data available for this role"
                }
            
            # Calculate skill gaps for this role
            current_skill_ids = [str(s["skillId"]) for s in user_skills if s.get("isCurrent", False)]
            
            skill_gaps = []
            for role_skill in role_skills:
                skill_id = str(role_skill["skillId"])
                if skill_id not in current_skill_ids:
                    skill_gaps.append({
                        "skillId": skill_id,
                        "name": role_skill["name"],
                        "importance": role_skill["importance"],
                        "category": role_skill.get("category"),
                        "learningPath": self._generate_learning_path(skill_id, user_skills)
                    })
            
            # Sort by importance
            skill_gaps.sort(key=lambda x: x["importance"], reverse=True)
            
            return {
                "targetRole": target_role,
                "recommendations": skill_gaps[:10],
                "currentCoverage": (len(role_skills) - len(skill_gaps)) / len(role_skills),
                "timeEstimate": self._estimate_learning_time(skill_gaps[:10])
            }
            
        except Exception as e:
            logger.error(f"Error getting career path recommendations: {str(e)}")
            raise DatabaseError(f"Failed to get career path recommendations: {str(e)}")
    
    def get_trending_skills(self, category: Optional[str] = None, 
                          time_window_days: int = 90) -> List[Dict[str, Any]]:
        """Get trending skills based on recent project requirements"""
        try:
            from datetime import datetime, timedelta
            
            cutoff_date = datetime.now() - timedelta(days=time_window_days)
            
            query = {"createdAt": {"$gte": cutoff_date}}
            if category:
                query["category"] = category
            
            recent_projects = list(self.db.projects.find(query))
            
            # Count skill occurrences
            skill_counts = defaultdict(int)
            skill_info = {}
            
            for project in recent_projects:
                for req_skill in project.get("requiredSkills", []):
                    skill_id = str(req_skill["skillId"])
                    skill_counts[skill_id] += 1
                    
                    if skill_id not in skill_info:
                        skill_doc = self.skill_extractor.get_skill_by_id(skill_id)
                        if skill_doc:
                            skill_info[skill_id] = skill_doc
            
            # Calculate trend scores
            trending_skills = []
            for skill_id, count in skill_counts.items():
                if skill_id in skill_info:
                    # Simple trend score based on frequency
                    trend_score = count / len(recent_projects) if recent_projects else 0
                    
                    trending_skills.append({
                        "skillId": skill_id,
                        "name": skill_info[skill_id]["name"],
                        "category": skill_info[skill_id].get("category"),
                        "trendScore": round(trend_score, 3),
                        "projectCount": count,
                        "demandGrowth": self._calculate_demand_growth(skill_id, time_window_days)
                    })
            
            return sorted(trending_skills, key=lambda x: x["trendScore"], reverse=True)[:20]
            
        except Exception as e:
            logger.error(f"Error getting trending skills: {str(e)}")
            return []
    
    def generate_recommendations_explanation(self, user_id: str, recommendations: List[Dict]) -> Dict[str, Any]:
        """Generate explanation for skill recommendations"""
        try:
            user_skills = self._get_user_skills(user_id)
            current_skill_ids = set(str(s["skillId"]) for s in user_skills if s.get("isCurrent", False))
            
            explanations = []
            
            for rec in recommendations:
                skill_id = rec["skillId"]
                skill_name = rec["skillName"]
                
                # Find related skills user has
                related_skills = []
                if skill_id in self.skill_extractor.similarity_matrix:
                    similarities = self.skill_extractor.similarity_matrix[skill_id]
                    for user_skill_id in current_skill_ids:
                        similarity = similarities.get(user_skill_id, 0.0)
                        if similarity > 0.4:
                            related_skill = self.skill_extractor.get_skill_by_id(user_skill_id)
                            if related_skill:
                                related_skills.append(related_skill["name"])
                
                if related_skills:
                    explanations.append(f"{skill_name}: Builds on your {', '.join(related_skills[:2])} experience")
                else:
                    explanations.append(f"{skill_name}: New growth area for your skill portfolio")
            
            return {
                "userId": user_id,
                "explanations": explanations,
                "summary": f"Recommended {len(recommendations)} skills based on market demand and your current expertise",
                "generatedAt": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error generating skill recommendation explanation: {e}")
            return {"error": str(e)}
    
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
            active_projects = list(self.db.projects.find({
                "status": {"$in": ["Planning", "Active"]}
            }))
            
            if not active_projects:
                logger.info("No active projects found for skill recommendations")
            
            return active_projects
        except Exception as e:
            logger.error(f"Error retrieving active projects: {str(e)}")
            raise DatabaseError(f"Failed to retrieve active projects: {str(e)}")
    
    def _enhance_with_learning_paths(self, recommendations: List[Dict], user_skills: List[Dict]) -> List[Dict]:
        """Add learning paths and prerequisites to recommendations"""
        enhanced = []
        
        for rec in recommendations:
            enhanced_rec = rec.copy()
            enhanced_rec["learningPath"] = self._generate_learning_path(rec["skillId"], user_skills)
            enhanced_rec["prerequisites"] = self._get_prerequisites(rec["skillId"], user_skills)
            enhanced_rec["estimatedHours"] = self._estimate_learning_hours(rec["skillId"])
            enhanced.append(enhanced_rec)
        
        return enhanced
    
    def _generate_learning_path(self, target_skill_id: str, user_skills: List[Dict]) -> List[Dict]:
        """Generate a learning path for acquiring a skill"""
        current_skill_ids = [str(s["skillId"]) for s in user_skills if s.get("isCurrent", False)]
        
        # Find skills similar to target that user already has
        similar_skills = self.skill_extractor.get_similar_skills_enhanced(
            target_skill_id, top_n=10, similarity_threshold=0.3
        )
        
        # Create learning path from most similar existing skill to target
        learning_path = []
        
        for similar in similar_skills:
            if similar["id"] in current_skill_ids:
                learning_path.append({
                    "step": len(learning_path) + 1,
                    "skillId": similar["id"],
                    "name": similar["name"],
                    "type": "foundation",
                    "similarity": similar["similarity"]
                })
                break
        
        # Add target skill
        target_skill = self.skill_extractor.get_skill_by_id(target_skill_id)
        if target_skill:
            learning_path.append({
                "step": len(learning_path) + 1,
                "skillId": target_skill_id,
                "name": target_skill["name"],
                "type": "target"
            })
        
        return learning_path
    
    def _get_prerequisites(self, skill_id: str, user_skills: List[Dict]) -> List[Dict]:
        """Get prerequisite skills for a target skill"""
        current_skill_ids = set(str(s["skillId"]) for s in user_skills if s.get("isCurrent", False))
        
        similar_skills = self.skill_extractor.get_similar_skills_enhanced(
            skill_id, top_n=5, similarity_threshold=0.8
        )
        
        prerequisites = []
        for skill in similar_skills:
            if skill["similarity"] > 0.85 and skill["id"] not in current_skill_ids:
                prerequisites.append({
                    "skillId": skill["id"],
                    "name": skill["name"],
                    "hasSkill": skill["id"] in current_skill_ids
                })
        
        return prerequisites
    
    def _estimate_learning_hours(self, skill_id: str) -> int:
        """Estimate learning hours for a skill"""
        skill = self.skill_extractor.get_skill_by_id(skill_id)
        if not skill:
            return 40  
        
        # Simplified estimation based on skill category
        category_hours = {
            "Programming Language": 80,
            "Framework": 60,
            "Tool": 30,
            "Methodology": 40,
            "Database": 50,
            "Cloud Platform": 45
        }
        
        return category_hours.get(skill.get("category", ""), 40)
    
    def _get_role_skill_requirements(self, role: str) -> List[Dict]:
        """Get skill requirements for a specific role"""
        # This would typically come from a role-skills mapping collection
        try:
            role_requirements = self.db.roleSkills.find({"role": role})
            return list(role_requirements)
        except:
            return []
    
    def _calculate_demand_growth(self, skill_id: str, time_window_days: int) -> float:
        """Calculate demand growth for a skill"""
        try:
            from datetime import datetime, timedelta
            
            current_period = datetime.now() - timedelta(days=time_window_days)
            previous_period = current_period - timedelta(days=time_window_days)
            
            current_count = self.db.projects.count_documents({
                "createdAt": {"$gte": current_period},
                "requiredSkills.skillId": skill_id
            })
            
            previous_count = self.db.projects.count_documents({
                "createdAt": {"$gte": previous_period, "$lt": current_period},
                "requiredSkills.skillId": skill_id
            })
            
            if previous_count == 0:
                return 1.0 if current_count > 0 else 0.0
            
            return (current_count - previous_count) / previous_count
            
        except Exception as e:
            logger.error(f"Error calculating demand growth: {e}")
            return 0.0
    
    def _estimate_learning_time(self, skills: List[Dict]) -> Dict[str, int]:
        """Estimate total learning time for a list of skills"""
        total_hours = sum(self._estimate_learning_hours(skill["skillId"]) for skill in skills)
        
        return {
            "totalHours": total_hours,
            "estimatedWeeks": max(1, total_hours // 10),  # Assuming 10 hours per week
            "estimatedMonths": max(1, total_hours // 40)   # Assuming 40 hours per month
        }