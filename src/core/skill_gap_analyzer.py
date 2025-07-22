"""
Skill gap analysis utilities
"""
from typing import List, Dict, Any, Optional
from src.utils.logger import logger

def identify_skill_gaps(user_skills: List[Dict], required_skills: List[Dict],
                       similarity_matrix: Dict[str, Dict[str, float]],
                       skills_list: List[Dict]) -> List[Dict[str, Any]]:
    """
    Identify skill gaps for a user relative to project requirements
    
    Args:
        user_skills: User's current skills
        required_skills: Project's required skills
        similarity_matrix: Skill similarity matrix
        skills_list: Complete list of skills for lookup
        
    Returns:
        List of skill gaps with recommendations
    """
    if not required_skills:
        return []
    
    try:
        user_skill_ids = set(str(skill["skillId"]) for skill in user_skills if skill.get("isCurrent", True))
        skill_lookup = {skill["_id"]: skill for skill in skills_list}
        
        gaps = []
        
        for req_skill in required_skills:
            req_skill_id = str(req_skill["skillId"])
            required_level = req_skill.get("proficiencyLevel", 3)
            
            # Check if user has this skill
            user_has_skill = False
            user_level = 0
            
            for user_skill in user_skills:
                if str(user_skill["skillId"]) == req_skill_id and user_skill.get("isCurrent", True):
                    user_has_skill = True
                    user_level = user_skill.get("proficiencyLevel", 0)
                    break
            
            skill_info = skill_lookup.get(req_skill_id, {})
            skill_name = skill_info.get("name", "Unknown Skill")
            
            if not user_has_skill:
                # Complete gap - user doesn't have this skill
                gap = {
                    "skillId": req_skill_id,
                    "skillName": skill_name,
                    "category": skill_info.get("category", "Unknown"),
                    "gapType": "missing",
                    "requiredLevel": required_level,
                    "currentLevel": 0,
                    "priority": "high" if required_level >= 4 else "medium",
                    "relatedSkills": _find_related_skills(req_skill_id, user_skill_ids, similarity_matrix, skill_lookup)
                }
                gaps.append(gap)
                
            elif user_level < required_level:
                # Proficiency gap - user has skill but not at required level
                gap = {
                    "skillId": req_skill_id,
                    "skillName": skill_name,
                    "category": skill_info.get("category", "Unknown"),
                    "gapType": "proficiency",
                    "requiredLevel": required_level,
                    "currentLevel": user_level,
                    "priority": "medium" if (required_level - user_level) <= 1 else "high",
                    "relatedSkills": []
                }
                gaps.append(gap)
        
        return gaps
        
    except Exception as e:
        logger.error(f"Error identifying skill gaps: {e}")
        return []

def _find_related_skills(target_skill_id: str, user_skill_ids: set, 
                        similarity_matrix: Dict[str, Dict[str, float]],
                        skill_lookup: Dict[str, Dict]) -> List[Dict[str, Any]]:
    """Find user's skills that are related to the target skill"""
    related = []
    
    if target_skill_id not in similarity_matrix:
        return related
    
    similarities = similarity_matrix[target_skill_id]
    
    for user_skill_id in user_skill_ids:
        similarity = similarities.get(user_skill_id, 0.0)
        if similarity > 0.3:  # Minimum similarity threshold
            skill_info = skill_lookup.get(user_skill_id, {})
            related.append({
                "skillId": user_skill_id,
                "skillName": skill_info.get("name", "Unknown"),
                "similarity": round(similarity, 3)
            })
    
    # Sort by similarity
    related.sort(key=lambda x: x["similarity"], reverse=True)
    return related[:3]  # Return top 3 related skills

def recommend_skills_for_user(user_skills: List[Dict], skill_extractor: Any,
                            active_projects: List[Dict], strategy: str = "balanced") -> List[Dict[str, Any]]:
    """
    Recommend skills for a user to learn based on different strategies
    
    Args:
        user_skills: User's current skills
        skill_extractor: Skill extractor instance
        active_projects: List of active projects
        strategy: Recommendation strategy ("balanced", "demand", "growth", "complementary")
        
    Returns:
        List of recommended skills
    """
    try:
        user_skill_ids = set(str(skill["skillId"]) for skill in user_skills if skill.get("isCurrent", True))
        
        # Collect skills from active projects
        project_skill_demand = {}
        for project in active_projects:
            for req_skill in project.get("requiredSkills", []):
                skill_id = str(req_skill["skillId"])
                if skill_id not in user_skill_ids:  # Only skills user doesn't have
                    weight = req_skill.get("proficiencyLevel", 3) / 5.0
                    project_skill_demand[skill_id] = project_skill_demand.get(skill_id, 0) + weight
        
        recommendations = []
        
        for skill_id, demand_score in project_skill_demand.items():
            skill_doc = skill_extractor.get_skill_by_id(skill_id)
            if not skill_doc:
                continue
            
            # Calculate different scores based on strategy
            if strategy == "demand":
                score = demand_score
            elif strategy == "growth":
                score = _calculate_growth_potential(skill_id, user_skill_ids, skill_extractor.similarity_matrix)
            elif strategy == "complementary":
                score = _calculate_complementary_score(skill_id, user_skill_ids, skill_extractor.similarity_matrix)
            else:  # balanced
                demand_weight = 0.4
                growth_weight = 0.3
                complementary_weight = 0.3
                
                growth_score = _calculate_growth_potential(skill_id, user_skill_ids, skill_extractor.similarity_matrix)
                complementary_score = _calculate_complementary_score(skill_id, user_skill_ids, skill_extractor.similarity_matrix)
                
                score = (demand_score * demand_weight + 
                        growth_score * growth_weight + 
                        complementary_score * complementary_weight)
            
            recommendations.append({
                "skillId": skill_id,
                "skillName": skill_doc["name"],
                "category": skill_doc.get("category", "Unknown"),
                "score": round(score, 3),
                "demandScore": round(demand_score, 3),
                "reasoning": _generate_skill_recommendation_reasoning(skill_id, user_skill_ids, skill_extractor, strategy)
            })
        
        # Sort by score and return top recommendations
        recommendations.sort(key=lambda x: x["score"], reverse=True)
        return recommendations
        
    except Exception as e:
        logger.error(f"Error recommending skills: {e}")
        return []

def _calculate_growth_potential(skill_id: str, user_skill_ids: set, 
                              similarity_matrix: Dict[str, Dict[str, float]]) -> float:
    """Calculate how easy it would be for user to learn this skill"""
    if skill_id not in similarity_matrix:
        return 0.3  # Default moderate potential
    
    max_similarity = 0.0
    similarities = similarity_matrix[skill_id]
    
    for user_skill_id in user_skill_ids:
        similarity = similarities.get(user_skill_id, 0.0)
        max_similarity = max(max_similarity, similarity)
    
    # Higher similarity = easier to learn = higher growth potential
    return max_similarity

def _calculate_complementary_score(skill_id: str, user_skill_ids: set,
                                 similarity_matrix: Dict[str, Dict[str, float]]) -> float:
    """Calculate how well this skill complements user's existing skills"""
    if skill_id not in similarity_matrix:
        return 0.5
    
    similarities = similarity_matrix[skill_id]
    complementary_scores = []
    
    for user_skill_id in user_skill_ids:
        similarity = similarities.get(user_skill_id, 0.0)
        # Sweet spot: not too similar (redundant) but not too different (unrelated)
        if 0.3 <= similarity <= 0.7:
            complementary_scores.append(similarity)
    
    return sum(complementary_scores) / len(complementary_scores) if complementary_scores else 0.3

def _generate_skill_recommendation_reasoning(skill_id: str, user_skill_ids: set,
                                           skill_extractor: Any, strategy: str) -> str:
    """Generate reasoning for why this skill is recommended"""
    skill_doc = skill_extractor.get_skill_by_id(skill_id)
    if not skill_doc:
        return "Skill information not available"
    
    skill_name = skill_doc["name"]
    
    # Find related skills user has
    related_skills = []
    if skill_id in skill_extractor.similarity_matrix:
        similarities = skill_extractor.similarity_matrix[skill_id]
        for user_skill_id in user_skill_ids:
            similarity = similarities.get(user_skill_id, 0.0)
            if similarity > 0.4:
                related_skill = skill_extractor.get_skill_by_id(user_skill_id)
                if related_skill:
                    related_skills.append(related_skill["name"])
    
    if strategy == "demand":
        return f"{skill_name} is in high demand across active projects"
    elif strategy == "growth":
        if related_skills:
            return f"Your experience with {', '.join(related_skills[:2])} makes {skill_name} easier to learn"
        else:
            return f"{skill_name} represents a new growth area for your skill set"
    elif strategy == "complementary":
        if related_skills:
            return f"{skill_name} complements your existing skills in {', '.join(related_skills[:2])}"
        else:
            return f"{skill_name} would diversify your skill portfolio"
    else:  # balanced
        reasons = []
        if related_skills:
            reasons.append(f"builds on your {related_skills[0]} experience")
        reasons.append("is in demand across projects")
        return f"{skill_name} {' and '.join(reasons)}"