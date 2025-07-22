"""
Enhanced Recommender - Main orchestrator for QRSCM recommendation system
"""
import logging
from typing import Dict, List, Any, Optional
from src.recommender.exceptions import ValidationError, ResourceNotFoundError, DatabaseError
from src.recommender.services.user_recommendation_service import UserRecommendationService
from src.recommender.services.project_recommendation_service import ProjectRecommendationService
from src.recommender.services.skill_recommendation_service import SkillRecommendationService
from src.recommender.services.skill_population_service import SkillPopulationService
from src.utils.feedback_manager import FeedbackManager
from src.utils.logger import logger

class EnhancedRecommender:
    """
    Main orchestrator for the enhanced recommendation system.
    Provides comprehensive matching, skill analysis, and feedback processing.
    """

    def __init__(self, db_client: Any, skill_extractor: Any):
        """
        Initialize the enhanced recommender system.

        Args:
            db_client: Database client instance.
            skill_extractor: Instance of EnhancedSkillExtractor.
        """
        self.db = db_client
        self.skill_extractor = skill_extractor

        # Initialize feedback manager
        self.feedback_manager = FeedbackManager(db_client)

        # Initialize specialized services with the feedback manager
        self.user_service = UserRecommendationService(
            db_client, skill_extractor, self.feedback_manager
        )
        self.project_service = ProjectRecommendationService(
            db_client, skill_extractor, self.feedback_manager
        )
        self.skill_service = SkillRecommendationService(
            db_client, skill_extractor
        )
        self.population_service = SkillPopulationService(
            db_client, skill_extractor
        )

        logger.info("EnhancedRecommender initialized with all services.")

    def recommend_users_for_project(
        self,
        project_id: str,
        limit: int = 10,
        diversity_weight: float = 0.1,
    ) -> List[Dict[str, Any]]:
        """
        Recommend users for a project, with optional diversity boosting.
        """
        logger.info(f"Recommending users for project: {project_id}, limit: {limit}")
        try:
            return self.user_service.get_recommendations(
                project_id, limit, diversity_weight
            )
        except Exception as e:
            logger.error(f"Error in recommend_users_for_project: {e}")
            raise

    def get_team_composition_suggestions(
        self, project_id: str, team_size: int = 5
    ) -> Dict[str, Any]:
        """
        Suggest an optimal team composition for a project.
        """
        logger.info(f"Getting team composition for project: {project_id}, team_size: {team_size}")
        try:
            return self.user_service.get_team_composition_suggestions(
                project_id, team_size
            )
        except Exception as e:
            logger.error(f"Error in get_team_composition_suggestions: {e}")
            raise

    def recommend_projects_for_user(
        self, user_id: str, limit: int = 10, include_confidence: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Recommend projects for a user, with optional confidence scores.
        """
        logger.info(f"Recommending projects for user: {user_id}, limit: {limit}")
        try:
            return self.project_service.get_recommendations(
                user_id, limit, include_confidence
            )
        except Exception as e:
            logger.error(f"Error in recommend_projects_for_user: {e}")
            raise

    def get_project_diversity_score(
        self, user_id: str, recommended_projects: List[Dict]
    ) -> float:
        """
        Calculate the diversity score for a list of recommended projects for a user.
        """
        logger.info(f"Calculating project diversity for user: {user_id}")
        try:
            return self.project_service.get_project_diversity_score(
                user_id, recommended_projects
            )
        except Exception as e:
            logger.error(f"Error in get_project_diversity_score: {e}")
            raise

    def recommend_skills_for_user(
        self, user_id: str, limit: int = 5, strategy: str = "balanced"
    ) -> List[Dict[str, Any]]:
        """
        Recommend skills for a user to learn, with different strategies.
        """
        logger.info(f"Recommending skills for user: {user_id}, limit: {limit}, strategy: {strategy}")
        try:
            return self.skill_service.get_recommendations(
                user_id, limit, strategy
            )
        except Exception as e:
            logger.error(f"Error in recommend_skills_for_user: {e}")
            raise

    def get_career_path_recommendations(
        self, user_id: str, target_role: str
    ) -> Dict[str, Any]:
        """
        Recommend skills for a user targeting a specific career role.
        """
        logger.info(f"Getting career path recommendations for user: {user_id}, role: {target_role}")
        try:
            return self.skill_service.get_career_path_recommendations(
                user_id, target_role
            )
        except Exception as e:
            logger.error(f"Error in get_career_path_recommendations: {e}")
            raise

    def get_trending_skills(
        self, category: Optional[str] = None, time_window_days: int = 90
    ) -> List[Dict[str, Any]]:
        """
        Get skills that are currently trending based on project demand.
        """
        logger.info(f"Getting trending skills, category: {category}, window: {time_window_days} days")
        try:
            return self.skill_service.get_trending_skills(
                category, time_window_days
            )
        except Exception as e:
            logger.error(f"Error in get_trending_skills: {e}")
            raise

    def populate_project_skills(
        self, project_id: str, confidence_threshold: float = 0.65
    ) -> Dict[str, Any]:
        """
        Extract and populate skills for a single project.
        """
        logger.info(f"Populating skills for project: {project_id}")
        try:
            return self.population_service.populate_project_required_skills(
                project_id, confidence_threshold
            )
        except Exception as e:
            logger.error(f"Error in populate_project_skills: {e}")
            raise

    def batch_populate_project_skills(
        self,
        status_filter: Optional[List[str]] = None,
        max_workers: int = 4,
        confidence_threshold: float = 0.65,
    ) -> Dict[str, Any]:
        """
        Batch populate skills for multiple projects.
        """
        logger.info(f"Batch populating project skills, filter: {status_filter}")
        try:
            return self.population_service.batch_populate_projects(
                status_filter, max_workers, confidence_threshold
            )
        except Exception as e:
            logger.error(f"Error in batch_populate_project_skills: {e}")
            raise

    def analyze_project_skills_comprehensive(
        self, project_id: str
    ) -> Dict[str, Any]:
        """
        Perform a comprehensive analysis of a project's skills.
        """
        logger.info(f"Analyzing skills comprehensively for project: {project_id}")
        try:
            return self.population_service.analyze_project_skills_comprehensive(
                project_id
            )
        except Exception as e:
            logger.error(f"Error in analyze_project_skills_comprehensive: {e}")
            raise

    def smart_skill_extraction(
        self, text: str, context: str = "project"
    ) -> Dict[str, Any]:
        """
        Perform context-aware skill extraction.
        """
        logger.info(f"Performing smart skill extraction for context: {context}")
        try:
            return self.population_service.smart_skill_extraction(text, context)
        except Exception as e:
            logger.error(f"Error in smart_skill_extraction: {e}")
            raise

    def process_feedback(
        self, feedback_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process user feedback to adapt recommendation models.
        """
        logger.info(f"Processing feedback for user: {feedback_data.get('userId')}, project: {feedback_data.get('projectId')}")
        
        if not isinstance(feedback_data, dict):
            raise ValidationError("Feedback data must be a dictionary")
        
        required_fields = ["userId", "projectId", "rating", "feedbackType"]
        for field in required_fields:
            if field not in feedback_data:
                raise ValidationError(f"Missing required feedback field: {field}")

        try:
            return self.feedback_manager.process_feedback(feedback_data)
        except Exception as e:
            logger.error(f"Error processing feedback: {str(e)}")
            raise DatabaseError(f"Failed to process feedback: {str(e)}")

    def get_feedback_analytics(self) -> Dict[str, Any]:
        """
        Retrieve analytics about the feedback system and its performance.
        """
        logger.info("Getting feedback analytics")
        try:
            return self.feedback_manager.get_feedback_analytics()
        except Exception as e:
            logger.error(f"Error getting feedback analytics: {e}")
            raise

    def reset_feedback_weights(self):
        """
        Reset adaptive weights in the feedback manager to their defaults.
        """
        logger.info("Resetting feedback weights to default")
        try:
            self.feedback_manager.reset_weights_to_default()
            return {
                "status": "success",
                "message": "Feedback weights reset to default",
            }
        except Exception as e:
            logger.error(f"Error resetting feedback weights: {e}")
            raise

    def generate_detailed_match_explanation(
        self, user_id: str, project_id: str
    ) -> Dict[str, Any]:
        """
        Generate detailed explanation for a user-project match.
        """
        logger.info(f"Generating match explanation for user: {user_id}, project: {project_id}")
        try:
            return self.user_service.generate_detailed_match_explanation(
                user_id, project_id
            )
        except Exception as e:
            logger.error(f"Error generating match explanation: {e}")
            raise

    def generate_skill_recommendations_explanation(
        self, user_id: str, recommendations: List[Dict]
    ) -> Dict[str, Any]:
        """
        Generate explanation for skill recommendations.
        """
        logger.info(f"Generating skill recommendation explanation for user: {user_id}")
        try:
            return self.skill_service.generate_recommendations_explanation(
                user_id, recommendations
            )
        except Exception as e:
            logger.error(f"Error generating skill recommendation explanation: {e}")
            raise