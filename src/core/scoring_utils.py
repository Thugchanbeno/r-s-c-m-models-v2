"""
Scoring utilities for user-project matching
"""
import logging
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime, timedelta
import numpy as np

from src.utils.logger import logger

def calculate_skill_match(user_skills: List[Dict], required_skills: List[Dict], 
                         similarity_matrix: Dict[str, Dict[str, float]], 
                         return_confidence: bool = False) -> float | Tuple[float, float]:
    """
    Calculate how well a user's skills match project requirements
    
    Args:
        user_skills: List of user skills with proficiency levels
        required_skills: List of required skills for project
        similarity_matrix: Skill similarity matrix
        return_confidence: Whether to return confidence score
        
    Returns:
        Skill match score (0-1) or tuple with confidence if requested
    """
    if not required_skills:
        return (1.0, 1.0) if return_confidence else 1.0
    
    if not user_skills:
        return (0.0, 0.0) if return_confidence else 0.0
    
    try:
        # Create user skill mapping
        user_skill_map = {}
        for skill in user_skills:
            if skill.get("isCurrent", True):  # Only consider current skills
                skill_id = str(skill["skillId"])
                proficiency = skill.get("proficiencyLevel", 3)
                user_skill_map[skill_id] = proficiency / 5.0  # Normalize to 0-1
        
        if not user_skill_map:
            return (0.0, 0.0) if return_confidence else 0.0
        
        total_weight = 0.0
        matched_weight = 0.0
        confidence_scores = []
        
        for req_skill in required_skills:
            req_skill_id = str(req_skill["skillId"])
            required_level = req_skill.get("proficiencyLevel", 3) / 5.0
            skill_weight = required_level  # Weight by importance
            
            total_weight += skill_weight
            
            # Direct match
            if req_skill_id in user_skill_map:
                user_level = user_skill_map[req_skill_id]
                # Score based on how well user level meets requirement
                level_match = min(user_level / required_level, 1.0) if required_level > 0 else 1.0
                matched_weight += skill_weight * level_match
                confidence_scores.append(1.0)  # High confidence for direct match
                continue
            
            # Similarity-based match
            best_similarity = 0.0
            best_user_level = 0.0
            
            if req_skill_id in similarity_matrix:
                for user_skill_id, user_level in user_skill_map.items():
                    similarity = similarity_matrix[req_skill_id].get(user_skill_id, 0.0)
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_user_level = user_level
            
            if best_similarity > 0.3:  # Minimum similarity threshold
                # Adjust match by similarity and level
                similarity_match = best_similarity * min(best_user_level / required_level, 1.0) if required_level > 0 else best_similarity
                matched_weight += skill_weight * similarity_match
                confidence_scores.append(best_similarity)  # Confidence based on similarity
            else:
                confidence_scores.append(0.0)  # No match found
        
        # Calculate final score
        skill_match_score = min(matched_weight / total_weight, 1.0) if total_weight > 0 else 0.0
        
        # Calculate confidence
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
        
        if return_confidence:
            return skill_match_score, avg_confidence
        
        return skill_match_score
        
    except Exception as e:
        logger.error(f"Error calculating skill match: {e}")
        return (0.0, 0.0) if return_confidence else 0.0

def calculate_user_availability(user_allocations: List[Dict], project: Dict) -> float:
    """
    Calculate user availability for a project
    
    Args:
        user_allocations: List of user's current allocations
        project: Project information
        
    Returns:
        Availability score (0-1)
    """
    try:
        current_date = datetime.now()
        project_start = project.get("startDate", current_date)
        project_end = project.get("endDate", current_date + timedelta(days=90))
        
        # Convert to datetime if needed
        if isinstance(project_start, str):
            project_start = datetime.fromisoformat(project_start.replace('Z', '+00:00'))
        if isinstance(project_end, str):
            project_end = datetime.fromisoformat(project_end.replace('Z', '+00:00'))
        
        total_project_days = max((project_end - project_start).days, 1)
        conflicting_days = 0
        
        for allocation in user_allocations:
            alloc_start = allocation.get("startDate", current_date)
            alloc_end = allocation.get("endDate", current_date + timedelta(days=30))
            
            # Convert to datetime if needed
            if isinstance(alloc_start, str):
                alloc_start = datetime.fromisoformat(alloc_start.replace('Z', '+00:00'))
            if isinstance(alloc_end, str):
                alloc_end = datetime.fromisoformat(alloc_end.replace('Z', '+00:00'))
            
            # Calculate overlap
            overlap_start = max(project_start, alloc_start)
            overlap_end = min(project_end, alloc_end)
            
            if overlap_start < overlap_end:
                overlap_days = (overlap_end - overlap_start).days
                allocation_percentage = allocation.get("allocationPercentage", 100) / 100.0
                conflicting_days += overlap_days * allocation_percentage
        
        # Calculate availability
        availability = max(0.0, 1.0 - (conflicting_days / total_project_days))
        return min(availability, 1.0)
        
    except Exception as e:
        logger.error(f"Error calculating user availability: {e}")
        return 0.5  # Default to moderate availability on error

def calculate_growth_opportunity(user_skills: List[Dict], required_skills: List[Dict],
                               similarity_matrix: Dict[str, Dict[str, float]],
                               return_confidence: bool = False) -> float | Tuple[float, float]:
    """
    Calculate growth opportunity score for a user on a project
    
    Args:
        user_skills: List of user skills
        required_skills: List of required skills
        similarity_matrix: Skill similarity matrix
        return_confidence: Whether to return confidence score
        
    Returns:
        Growth opportunity score (0-1) or tuple with confidence
    """
    if not required_skills:
        return (0.0, 0.0) if return_confidence else 0.0
    
    try:
        user_skill_ids = set(str(skill["skillId"]) for skill in user_skills if skill.get("isCurrent", True))
        
        growth_opportunities = []
        confidence_scores = []
        
        for req_skill in required_skills:
            req_skill_id = str(req_skill["skillId"])
            
            # If user already has this skill, no growth opportunity
            if req_skill_id in user_skill_ids:
                growth_opportunities.append(0.0)
                confidence_scores.append(1.0)  # High confidence - we know they have it
                continue
            
            # Calculate learning opportunity based on similar skills
            max_similarity = 0.0
            
            if req_skill_id in similarity_matrix:
                for user_skill_id in user_skill_ids:
                    similarity = similarity_matrix[req_skill_id].get(user_skill_id, 0.0)
                    max_similarity = max(max_similarity, similarity)
            
            # Growth opportunity is higher when user has related skills
            if max_similarity > 0.3:
                # Scale growth opportunity by similarity (easier to learn related skills)
                growth_score = 0.8 * max_similarity  # Max 0.8 for learnable skills
                growth_opportunities.append(growth_score)
                confidence_scores.append(max_similarity)
            else:
                # New skill area - moderate growth opportunity
                growth_opportunities.append(0.3)
                confidence_scores.append(0.3)
        
        # Calculate average growth opportunity
        avg_growth = sum(growth_opportunities) / len(growth_opportunities) if growth_opportunities else 0.0
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
        
        if return_confidence:
            return avg_growth, avg_confidence
        
        return avg_growth
        
    except Exception as e:
        logger.error(f"Error calculating growth opportunity: {e}")
        return (0.0, 0.0) if return_confidence else 0.0

def calculate_project_complexity(project: Dict) -> float:
    """
    Calculate project complexity score
    
    Args:
        project: Project information
        
    Returns:
        Complexity score (0-1)
    """
    try:
        complexity_factors = []
        
        # Number of required skills
        required_skills = project.get("requiredSkills", [])
        skill_complexity = min(len(required_skills) / 10.0, 1.0)  # Normalize by 10 skills
        complexity_factors.append(skill_complexity)
        
        # Average proficiency level required
        if required_skills:
            avg_proficiency = sum(skill.get("proficiencyLevel", 3) for skill in required_skills) / len(required_skills)
            proficiency_complexity = avg_proficiency / 5.0
            complexity_factors.append(proficiency_complexity)
        
        # Project duration
        start_date = project.get("startDate")
        end_date = project.get("endDate")
        if start_date and end_date:
            if isinstance(start_date, str):
                start_date = datetime.fromisoformat(start_date.replace('Z', '+00:00'))
            if isinstance(end_date, str):
                end_date = datetime.fromisoformat(end_date.replace('Z', '+00:00'))
            
            duration_days = (end_date - start_date).days
            duration_complexity = min(duration_days / 365.0, 1.0)  # Normalize by 1 year
            complexity_factors.append(duration_complexity)
        
        # Calculate average complexity
        return sum(complexity_factors) / len(complexity_factors) if complexity_factors else 0.5
        
    except Exception as e:
        logger.error(f"Error calculating project complexity: {e}")
        return 0.5

def calculate_team_diversity_score(team_members: List[Dict], similarity_matrix: Dict[str, Dict[str, float]]) -> float:
    """
    Calculate diversity score for a team
    
    Args:
        team_members: List of team member skill profiles
        similarity_matrix: Skill similarity matrix
        
    Returns:
        Diversity score (0-1)
    """
    if len(team_members) < 2:
        return 1.0
    
    try:
        # Get skill sets for each team member
        member_skills = []
        for member in team_members:
            skills = set(str(skill["skillId"]) for skill in member.get("skills", []) if skill.get("isCurrent", True))
            member_skills.append(skills)
        
        # Calculate pairwise diversity
        diversity_scores = []
        for i in range(len(member_skills)):
            for j in range(i + 1, len(member_skills)):
                skills_i = member_skills[i]
                skills_j = member_skills[j]
                
                # Jaccard distance (1 - Jaccard similarity)
                intersection = len(skills_i & skills_j)
                union = len(skills_i | skills_j)
                
                if union > 0:
                    jaccard_similarity = intersection / union
                    diversity_scores.append(1.0 - jaccard_similarity)
                else:
                    diversity_scores.append(1.0)
        
        return sum(diversity_scores) / len(diversity_scores) if diversity_scores else 0.0
        
    except Exception as e:
        logger.error(f"Error calculating team diversity: {e}")
        return 0.5