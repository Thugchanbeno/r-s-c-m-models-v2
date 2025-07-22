"""
Explanation generators for QRSCM recommendations
"""
import logging
from typing import List, Dict, Any, Optional

from src.utils.logger import logger

def generate_user_recommendation_explanation(user_skills: List[Dict], required_skills: List[Dict], 
                                           availability: float, similarity_matrix: Dict, 
                                           skills_list: List[Dict]) -> List[str]:
    """Generate explanation for why a user is recommended for a project"""
    current_skills = [s for s in user_skills if s.get("isCurrent", False)]
    desired_skills = [s for s in user_skills if s.get("isDesired", False) and not s.get("isCurrent", False)]
    
    explanation = []
    skill_id_to_name = {str(skill["_id"]): skill["name"] for skill in skills_list}
    
    if not required_skills:
        explanation.append("This project has no specific skill requirements defined")
        if current_skills:
            explanation.append(f"Your {len(current_skills)} current skills could be valuable")
        return explanation
    
    match_analysis = _analyze_skill_matches(current_skills, required_skills, similarity_matrix, skill_id_to_name)

    if match_analysis["direct_matches"]:
        explanation.extend(_generate_direct_match_explanations(match_analysis["direct_matches"]))
    if match_analysis["similar_matches"]:
        explanation.extend(_generate_similar_match_explanations(match_analysis["similar_matches"]))
    if match_analysis["no_matches"]:
        explanation.extend(_generate_gap_explanations(match_analysis["no_matches"]))
    
    explanation.extend(_generate_availability_explanation(availability))
    
    growth_explanation = _generate_growth_explanation(desired_skills, required_skills, skill_id_to_name)
    if growth_explanation:
        explanation.extend(growth_explanation)
    
    explanation.extend(_generate_overall_assessment(match_analysis, availability, len(desired_skills)))
    
    return explanation

def generate_project_recommendation_explanation(user_skills: List[Dict], required_skills: List[Dict],
                                              similarity_matrix: Dict, skills_list: List[Dict]) -> List[str]:
    """Generate explanation for why a project is recommended for a user"""
    current_skills = [s for s in user_skills if s.get("isCurrent", False)]
    desired_skills = [s for s in user_skills if s.get("isDesired", False) and not s.get("isCurrent", False)]
    
    explanation = []
    skill_id_to_name = {str(skill["_id"]): skill["name"] for skill in skills_list}
    
    if not required_skills:
        explanation.append("This project is suitable for your general skill set")
        return explanation
    
    match_analysis = _analyze_skill_matches(current_skills, required_skills, similarity_matrix, skill_id_to_name)

    if match_analysis["direct_matches"]:
        explanation.append(f"You have {len(match_analysis['direct_matches'])} skills directly required")
        top_matches = [match["skill_name"] for match in match_analysis["direct_matches"][:3]]
        explanation.append(f"Your expertise in {', '.join(top_matches)} makes you well-suited")
    
    if match_analysis["similar_matches"]:
        explanation.append(f"Your background in {len(match_analysis['similar_matches'])} related areas is valuable")
        for match in match_analysis["similar_matches"][:2]:
            explanation.append(
                f"Your {match['user_skill_name']} experience is {int(match['similarity']*100)}% "
                f"relevant to required {match['skill_name']}"
            )

    matching_desired = _count_matching_desired_skills(desired_skills, required_skills)
    if matching_desired > 0:
        explanation.append(f"This project helps you develop {matching_desired} skills you want to learn")
    
    challenge_level = _assess_challenge_level(match_analysis, len(required_skills))
    explanation.append(f"Challenge level: {challenge_level}")
    
    return explanation

def _analyze_skill_matches(current_skills: List[Dict], required_skills: List[Dict],
                          similarity_matrix: Dict, skill_id_to_name: Dict) -> Dict:
    """Analyze skill matches between user and project requirements"""
    direct_matches = []
    similar_matches = []
    no_matches = []
    
    current_skill_ids = {str(skill["skillId"]): skill for skill in current_skills}
    
    for req_skill in required_skills:
        req_skill_id = str(req_skill["skillId"])
        req_skill_name = skill_id_to_name.get(req_skill_id, "Unknown Skill")
        importance = req_skill.get("proficiencyLevel", 3)
        
        if req_skill_id in current_skill_ids:
            user_skill = current_skill_ids[req_skill_id]
            proficiency = user_skill.get("proficiency", 3)
            direct_matches.append({
                "skill_id": req_skill_id,
                "skill_name": req_skill_name,
                "user_proficiency": proficiency,
                "required_level": importance,
                "match_quality": "excellent" if proficiency >= importance else "good"
            })
        else:
            best_similar = _find_best_similar_match(req_skill_id, current_skills, similarity_matrix, skill_id_to_name)
            
            if best_similar and best_similar["similarity"] >= 0.6:
                similar_matches.append({
                    "skill_id": req_skill_id,
                    "skill_name": req_skill_name,
                    "user_skill_id": best_similar["user_skill_id"],
                    "user_skill_name": best_similar["user_skill_name"],
                    "similarity": best_similar["similarity"],
                    "required_level": importance
                })
            else:
                no_matches.append({
                    "skill_id": req_skill_id,
                    "skill_name": req_skill_name,
                    "required_level": importance,
                    "is_critical": importance >= 4
                })
    
    return {
        "direct_matches": direct_matches,
        "similar_matches": similar_matches,
        "no_matches": no_matches
    }

def _find_best_similar_match(req_skill_id: str, current_skills: List[Dict],
                           similarity_matrix: Dict, skill_id_to_name: Dict) -> Optional[Dict]:
    """Find the best similar skill match for a required skill"""
    if req_skill_id not in similarity_matrix:
        return None
    
    best_match = None
    best_similarity = 0.0
    
    for user_skill in current_skills:
        user_skill_id = str(user_skill["skillId"])
        if user_skill_id in similarity_matrix[req_skill_id]:
            similarity = similarity_matrix[req_skill_id][user_skill_id]
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = {
                    "user_skill_id": user_skill_id,
                    "user_skill_name": skill_id_to_name.get(user_skill_id, "Unknown"),
                    "similarity": similarity
                }
    
    return best_match

def _generate_direct_match_explanations(direct_matches: List[Dict]) -> List[str]:
    """Generate explanations for direct skill matches"""
    explanations = []
    total_matches = len(direct_matches)
    
    if total_matches == 1:
        match = direct_matches[0]
        explanations.append(f"Direct match: {match['skill_name']}")
    else:
        explanations.append(f"Has {total_matches} directly matching skills")
        
        top_skills = [match["skill_name"] for match in direct_matches[:3]]
        explanations.append(f"Strong in: {', '.join(top_skills)}")
        excellent_matches = [m for m in direct_matches if m["match_quality"] == "excellent"]
        if excellent_matches:
            explanations.append(f"Exceeds requirements in {len(excellent_matches)} skills")
    
    return explanations

def _generate_similar_match_explanations(similar_matches: List[Dict]) -> List[str]:
    """Generate explanations for similar skill matches"""
    explanations = []
    
    explanations.append(f"Has {len(similar_matches)} skills in related areas")
    
    for match in similar_matches[:2]:
        similarity_pct = int(match["similarity"] * 100)
        explanations.append(
            f"{match['user_skill_name']} provides {similarity_pct}% of needed {match['skill_name']} knowledge"
        )
    
    return explanations

def _generate_gap_explanations(no_matches: List[Dict]) -> List[str]:
    """Generate explanations for skill gaps"""
    explanations = []
    
    if not no_matches:
        return explanations
    
    total_gaps = len(no_matches)
    critical_gaps = [gap for gap in no_matches if gap["is_critical"]]
    
    if critical_gaps:
        explanations.append(f"Missing {len(critical_gaps)} critical skills")
        if len(critical_gaps) <= 2:
            skill_names = [gap["skill_name"] for gap in critical_gaps]
            explanations.append(f"Needs development in: {', '.join(skill_names)}")
    elif total_gaps <= 3:
        skill_names = [gap["skill_name"] for gap in no_matches]
        explanations.append(f"Could benefit from: {', '.join(skill_names)}")
    else:
        explanations.append(f"Has skill gaps in {total_gaps} areas")
    
    return explanations

def _generate_availability_explanation(availability: float) -> List[str]:
    """Generate availability explanations"""
    explanations = []
    
    if availability >= 0.9:
        explanations.append("Highly available (90%+ capacity)")
    elif availability >= 0.7:
        explanations.append(f"Good availability ({int(availability*100)}% capacity)")
    elif availability >= 0.5:
        explanations.append(f"Moderate availability ({int(availability*100)}% capacity)")
    elif availability >= 0.3:
        explanations.append(f"Limited availability ({int(availability*100)}% capacity)")
    else:
        explanations.append(f"Very limited availability ({int(availability*100)}% capacity)")
        explanations.append("May require schedule adjustments")
    
    return explanations

def _generate_growth_explanation(desired_skills: List[Dict], required_skills: List[Dict],
                               skill_id_to_name: Dict) -> List[str]:
    """Generate growth opportunity explanations"""
    explanations = []
    
    if not desired_skills or not required_skills:
        return explanations
    
    desired_skill_ids = set(str(skill["skillId"]) for skill in desired_skills)
    required_skill_ids = set(str(skill["skillId"]) for skill in required_skills)
    
    matching_desired = desired_skill_ids & required_skill_ids
    
    if matching_desired:
        if len(matching_desired) == 1:
            skill_name = skill_id_to_name.get(list(matching_desired)[0], "a desired skill")
            explanations.append(f"Opportunity to develop {skill_name}")
        else:
            explanations.append(f"Opportunity to develop {len(matching_desired)} desired skills")
    else:
        explanations.append("Limited alignment with learning goals")
    
    return explanations

def _count_matching_desired_skills(desired_skills: List[Dict], required_skills: List[Dict]) -> int:
    """Count matching desired skills"""
    desired_skill_ids = set(str(skill["skillId"]) for skill in desired_skills)
    required_skill_ids = set(str(skill["skillId"]) for skill in required_skills)
    return len(desired_skill_ids & required_skill_ids)

def _assess_challenge_level(match_analysis: Dict, total_required: int) -> str:
    """Assess the challenge level of a project for a user"""
    direct_matches = len(match_analysis["direct_matches"])
    similar_matches = len(match_analysis["similar_matches"])
    no_matches = len(match_analysis["no_matches"])
    
    coverage_ratio = (direct_matches + similar_matches * 0.7) / max(total_required, 1)
    
    if coverage_ratio >= 0.8:
        return "Good fit - mostly within expertise"
    elif coverage_ratio >= 0.6:
        return "Moderate stretch - some new learning required"
    elif coverage_ratio >= 0.4:
        return "Significant challenge - substantial skill development needed"
    else:
        return "High challenge - major skill gaps to address"

def _generate_overall_assessment(match_analysis: Dict, availability: float, desired_count: int) -> List[str]:
    """Generate overall assessment"""
    explanations = []
    
    total_matches = len(match_analysis["direct_matches"]) + len(match_analysis["similar_matches"])
    total_gaps = len(match_analysis["no_matches"])
    
    if total_matches >= total_gaps and availability >= 0.7:
        explanations.append("Strong overall candidate for this project")
    elif total_matches > 0 and availability >= 0.5:
        explanations.append("Good candidate with some areas for development")
    elif availability >= 0.7:
        explanations.append("Available but would need skill development")
    else:
        explanations.append("Consider for future projects after skill/availability improvement")
    
    return explanations

def generate_detailed_skill_explanation(skill_match_score: float, growth_score: float,
                                      availability_score: float, confidence_score: float) -> Dict[str, Any]:
    """Generate detailed explanation with confidence indicators"""
    
    explanation = {
        "summary": _generate_score_summary(skill_match_score, growth_score, availability_score),
        "confidence": _generate_confidence_explanation(confidence_score),
        "breakdown": {
            "skillMatch": _explain_skill_match_score(skill_match_score),
            "growthOpportunity": _explain_growth_score(growth_score),
            "availability": _explain_availability_score(availability_score)
        },
        "recommendations": _generate_actionable_recommendations(
            skill_match_score, growth_score, availability_score, confidence_score
        )
    }
    
    return explanation

def _generate_score_summary(skill_match: float, growth: float, availability: float) -> str:
    """Generate overall score summary"""
    scores = [
        ("skill match", skill_match),
        ("growth potential", growth),
        ("availability", availability)
    ]
    
    scores.sort(key=lambda x: x[1], reverse=True)
    strongest = scores[0][0]
    
    overall = (skill_match + growth + availability) / 3
    
    if overall >= 0.8:
        return f"Excellent candidate with particularly strong {strongest}"
    elif overall >= 0.6:
        return f"Good candidate with strong {strongest}"
    elif overall >= 0.4:
        return f"Moderate fit, best in {strongest}"
    else:
        return f"Limited fit, some potential in {strongest}"

def _generate_confidence_explanation(confidence: float) -> str:
    """Generate confidence explanation"""
    if confidence >= 0.8:
        return "High confidence in this assessment"
    elif confidence >= 0.6:
        return "Good confidence in this assessment"
    elif confidence >= 0.4:
        return "Moderate confidence - some uncertainty in skill matching"
    else:
        return "Low confidence - limited data for accurate assessment"

def _explain_skill_match_score(score: float) -> str:
    """Explain skill match score"""
    if score >= 0.8:
        return "Strong alignment with required skills"
    elif score >= 0.6:
        return "Good skill alignment with some gaps"
    elif score >= 0.4:
        return "Partial skill match - development needed"
    else:
        return "Limited skill match - significant learning required"

def _explain_growth_score(score: float) -> str:
    """Explain growth score"""
    if score >= 0.8:
        return "Excellent growth opportunity aligned with career goals"
    elif score >= 0.6:
        return "Good learning opportunity"
    elif score >= 0.4:
        return "Some growth potential"
    else:
        return "Limited growth opportunity"

def _explain_availability_score(score: float) -> str:
    """Explain availability score"""
    if score >= 0.8:
        return "High availability for immediate assignment"
    elif score >= 0.6:
        return "Good availability with minor scheduling considerations"
    elif score >= 0.4:
        return "Moderate availability - coordination needed"
    else:
        return "Limited availability - major scheduling challenges"

def _generate_actionable_recommendations(skill_match: float, growth: float, 
                                       availability: float, confidence: float) -> List[str]:
    """Generate actionable recommendations"""
    recommendations = []
    
    if skill_match < 0.5:
        recommendations.append("Consider skill development plan before assignment")
    
    if growth > 0.7:
        recommendations.append("Excellent learning opportunity - prioritize for development")
    
    if availability < 0.5:
        recommendations.append("Review current allocations to improve availability")
    
    if confidence < 0.6:
        recommendations.append("Gather additional skill assessment data")
    
    combined_score = (skill_match + availability) / 2
    if combined_score >= 0.7:
        recommendations.append("Ready for immediate consideration")
    elif combined_score >= 0.5:
        recommendations.append("Good candidate with preparation")
    
    return recommendations