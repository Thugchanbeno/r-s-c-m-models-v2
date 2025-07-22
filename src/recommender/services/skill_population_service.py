"""
Skill Population Service for QRSCM Models
"""
import logging
from typing import Dict, List, Any, Optional, Tuple
from bson.objectid import ObjectId
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from src.recommender.exceptions import ValidationError, ResourceNotFoundError, DatabaseError
from src.utils.logger import logger

class SkillPopulationService:
    def __init__(self, db_client, skill_extractor):
        self.db = db_client
        self.skill_extractor = skill_extractor
        self.executor = ThreadPoolExecutor(max_workers=4)

    def populate_project_required_skills(self, project_id: str, confidence_threshold: float = 0.65) -> Dict[str, Any]:
        """Extract and populate skills for a single project"""
        try:
            project = self.db.projects.find_one({"_id": ObjectId(project_id)})
            if not project:
                return {"status": "error", "message": "Project not found"}
                
            if project.get("requiredSkills") and len(project.get("requiredSkills")) > 0:
                return {"status": "skipped", "message": "Project already has required skills"}
            
            # Extract skills from project description
            extracted_skills = self.skill_extractor.extract_skills(
                project.get("description", ""),
                threshold=confidence_threshold,
                confidence_threshold=0.65
            )
            
            if not extracted_skills:
                logger.warning(f"No skills extracted from project {project_id}")
                return {"status": "warning", "message": "No skills extracted from description"}
            
            required_skills = self._convert_to_required_skills_format(extracted_skills)
            
            self.db.projects.update_one(
                {"_id": ObjectId(project_id)},
                {"$set": {"requiredSkills": required_skills}}
            )
            
            skill_names = [skill["name"] for skill in extracted_skills]
            logger.info(f"Added skills to project {project_id}: {', '.join(skill_names)}")
            
            return {
                "status": "success", 
                "message": f"Added {len(required_skills)} required skills",
                "skills": required_skills,
                "extractedSkills": extracted_skills
            }
            
        except Exception as e:
            logger.error(f"Error populating skills for project {project_id}: {str(e)}")
            return {"status": "error", "message": str(e)}
    
    def batch_populate_projects(self, status_filter: Optional[List[str]] = None,
                              max_workers: int = 4, confidence_threshold: float = 0.65) -> Dict[str, Any]:
        """Batch populate skills for multiple projects"""
        query = self._build_batch_query(status_filter)
        
        try:
            projects = list(self.db.projects.find(query))
            
            results = {
                "total": len(projects),
                "success": 0,
                "skipped": 0,
                "warnings": 0,
                "errors": 0,
                "details": [],
                "processingTime": 0
            }
            
            start_time = time.time()
            
            # Process in batches for better performance
            batch_size = max_workers * 2
            for i in range(0, len(projects), batch_size):
                batch = projects[i:i + batch_size]
                batch_results = self._process_project_batch(batch, confidence_threshold)
                
                for result in batch_results:
                    if result["result"]["status"] == "success":
                        results["success"] += 1
                    elif result["result"]["status"] == "skipped":
                        results["skipped"] += 1
                    elif result["result"]["status"] == "warning":
                        results["warnings"] += 1
                    else:
                        results["errors"] += 1
                    
                    results["details"].append(result)
            
            results["processingTime"] = round(time.time() - start_time, 2)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in batch population: {str(e)}")
            return {"status": "error", "message": str(e)}
    
    def analyze_project_skills_comprehensive(self, project_id: str) -> Dict[str, Any]:
        """Perform comprehensive analysis of a project's skills"""
        try:
            project = self.db.projects.find_one({"_id": ObjectId(project_id)})
            if not project:
                return {"status": "error", "message": "Project not found"}
            
            current_skills = project.get("requiredSkills", [])
            
            # Extract skills with higher confidence for comparison
            extracted_skills = self.skill_extractor.extract_skills(
                project.get("description", ""),
                threshold=0.5,
                confidence_threshold=0.65
            )
            
            # Analyze skill coverage and gaps
            analysis = self._perform_skill_analysis(current_skills, extracted_skills)
            
            # Get skill category distribution
            category_analysis = self._analyze_skill_categories(extracted_skills)
            
            # Get confidence scores for current skills
            confidence_analysis = self._analyze_skill_confidence(current_skills, extracted_skills)
            
            return {
                "status": "success",
                "projectId": project_id,
                "analysis": analysis,
                "categoryDistribution": category_analysis,
                "confidenceAnalysis": confidence_analysis,
                "recommendations": self._generate_skill_recommendations(analysis)
            }
            
        except Exception as e:
            logger.error(f"Error analyzing skills for project {project_id}: {str(e)}")
            return {"status": "error", "message": str(e)}
    
    def smart_skill_extraction(self, text: str, context: str = "project") -> Dict[str, Any]:
        """Enhanced skill extraction with context awareness"""
        try:
            # Use different thresholds based on context
            thresholds = {
                "project": {"threshold": 0.65, "confidence": 0.8},
                "resume": {"threshold": 0.7, "confidence": 0.85},
                "job_posting": {"threshold": 0.6, "confidence": 0.75}
            }
            
            config = thresholds.get(context, thresholds["project"])
            
            extracted_skills = self.skill_extractor.extract_skills(
                text,
                threshold=config["threshold"],
                confidence_threshold=config["confidence"]
            )
            
            # Enhance with skill relationships
            enhanced_skills = []
            for skill in extracted_skills:
                enhanced_skill = skill.copy()
                enhanced_skill["relatedSkills"] = self.skill_extractor.get_similar_skills_enhanced(
                    skill["id"], top_n=3, similarity_threshold=0.7
                )
                enhanced_skills.append(enhanced_skill)
            
            # Group by categories
            categorized_skills = self._categorize_skills(enhanced_skills)
            
            return {
                "extractedSkills": enhanced_skills,
                "categorizedSkills": categorized_skills,
                "totalCount": len(enhanced_skills),
                "context": context,
                "extractionConfig": config
            }
            
        except Exception as e:
            logger.error(f"Error in smart skill extraction: {e}")
            return {"error": str(e)}
    
    def _build_batch_query(self, status_filter: Optional[List[str]]) -> Dict:
        """Build MongoDB query for batch processing"""
        query = {}
        if status_filter:
            query["status"] = {"$in": status_filter}
        
        query["$or"] = [
            {"requiredSkills": {"$exists": False}},
            {"requiredSkills": {"$size": 0}},
            {"requiredSkills": None}
        ]
        
        return query
    
    def _process_project_batch(self, projects: List[Dict], confidence_threshold: float) -> List[Dict]:
        """Process a batch of projects in parallel"""
        results = []
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_project = {
                executor.submit(self.populate_project_required_skills, str(project["_id"]), confidence_threshold): project
                for project in projects
            }
            
            for future in as_completed(future_to_project):
                project = future_to_project[future]
                try:
                    result = future.result()
                    results.append({
                        "projectId": str(project["_id"]),
                        "projectName": project.get("name", "Unknown"),
                        "result": result
                    })
                except Exception as e:
                    logger.error(f"Error processing project {project.get('_id')}: {e}")
                    results.append({
                        "projectId": str(project["_id"]),
                        "projectName": project.get("name", "Unknown"),
                        "result": {"status": "error", "message": str(e)}
                    })
        
        return results
    
    def _convert_to_required_skills_format(self, extracted_skills: List[Dict]) -> List[Dict]:
        """Convert extracted skills to required skills format"""
        required_skills = []
        
        for i, skill in enumerate(extracted_skills[:8]):  # Limit to top 8 skills
            confidence = skill.get("similarity", 1.0)
            
            # Determine proficiency level based on confidence and position
            if i < 2 and confidence > 0.8:
                proficiency_level = 5  # High priority, high confidence
            elif i < 4 and confidence > 0.7:
                proficiency_level = 4  # Medium-high priority
            elif confidence > 0.75:
                proficiency_level = 3  # Medium priority
            else:
                proficiency_level = 2  # Lower priority
            
            required_skills.append({
                "skillId": skill["id"],
                "proficiencyLevel": proficiency_level,
                "isRequired": i < 5,  # First 5 are required
                "confidence": round(confidence, 3)
            })
        
        return required_skills
    
    def _perform_skill_analysis(self, current_skills: List[Dict], extracted_skills: List[Dict]) -> Dict:
        """Perform comprehensive skill analysis"""
        current_skill_ids = set(str(skill["skillId"]) for skill in current_skills)
        extracted_skill_ids = set(skill["id"] for skill in extracted_skills)
        
        missing_skills = []
        for skill in extracted_skills:
            if skill["id"] not in current_skill_ids:
                missing_skills.append(skill)
        
        potentially_irrelevant = []
        for skill in current_skills:
            skill_id = str(skill["skillId"])
            if skill_id not in extracted_skill_ids:
                skill_doc = self.skill_extractor.get_skill_by_id(skill_id)
                if skill_doc:
                    potentially_irrelevant.append({
                        "id": skill_id,
                        "name": skill_doc["name"],
                        "category": skill_doc.get("category"),
                        "currentProficiency": skill.get("proficiencyLevel", 3)
                    })
        
        return {
            "currentSkillCount": len(current_skills),
            "extractedSkillCount": len(extracted_skills),
            "matchingSkills": len(current_skill_ids & extracted_skill_ids),
            "missingSkills": missing_skills[:5],
            "potentiallyIrrelevant": potentially_irrelevant,
            "coverageScore": len(current_skill_ids & extracted_skill_ids) / max(len(extracted_skill_ids), 1)
        }
    
    def _analyze_skill_categories(self, skills: List[Dict]) -> Dict:
        """Analyze skill distribution by categories"""
        category_counts = {}
        for skill in skills:
            category = skill.get("category", "Unknown")
            category_counts[category] = category_counts.get(category, 0) + 1
        
        total_skills = len(skills)
        category_percentages = {
            category: round((count / total_skills) * 100, 1)
            for category, count in category_counts.items()
        }
        
        return {
            "counts": category_counts,
            "percentages": category_percentages,
            "mostCommon": max(category_counts.items(), key=lambda x: x[1])[0] if category_counts else None
        }
    
    def _analyze_skill_confidence(self, current_skills: List[Dict], extracted_skills: List[Dict]) -> Dict:
        """Analyze confidence levels of skills"""
        extracted_skill_map = {skill["id"]: skill for skill in extracted_skills}
        
        confidence_analysis = []
        for skill in current_skills:
            skill_id = str(skill["skillId"])
            extracted_skill = extracted_skill_map.get(skill_id)
            
            if extracted_skill:
                confidence_analysis.append({
                    "skillId": skill_id,
                    "extractionConfidence": extracted_skill.get("similarity", 0),
                    "currentProficiency": skill.get("proficiencyLevel", 3),
                    "status": "confirmed"
                })
            else:
                confidence_analysis.append({
                    "skillId": skill_id,
                    "extractionConfidence": 0,
                    "currentProficiency": skill.get("proficiencyLevel", 3),
                    "status": "not_extracted"
                })
        
        avg_confidence = sum(
            item["extractionConfidence"] for item in confidence_analysis
        ) / len(confidence_analysis) if confidence_analysis else 0
        
        return {
            "skillAnalysis": confidence_analysis,
            "averageConfidence": round(avg_confidence, 3),
            "confirmedSkills": len([item for item in confidence_analysis if item["status"] == "confirmed"])
        }
    
    def _generate_skill_recommendations(self, analysis: Dict) -> List[str]:
        """Generate recommendations based on analysis"""
        recommendations = []
        
        if analysis["coverageScore"] < 0.5:
            recommendations.append("Consider adding more skills from the extracted list to improve project coverage")
        
        if len(analysis["missingSkills"]) > 3:
            recommendations.append("Several important skills were identified in the description but not in requirements")
        
        if len(analysis["potentiallyIrrelevant"]) > 2:
            recommendations.append("Some current required skills may not be relevant based on the project description")
        
        if analysis["coverageScore"] > 0.8:
            recommendations.append("Skill requirements are well-aligned with the project description")
        
        return recommendations
    
    def _categorize_skills(self, skills: List[Dict]) -> Dict[str, List[Dict]]:
        """Group skills by category"""
        categorized = {}
        for skill in skills:
            category = skill.get("category", "Unknown")
            if category not in categorized:
                categorized[category] = []
            categorized[category].append(skill)
        
        return categorized