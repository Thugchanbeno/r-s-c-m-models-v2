"""
Feedback Manager for QRSCM Models
Handles user feedback and adaptive learning
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from collections import defaultdict
import numpy as np

from src.utils.logger import logger

class FeedbackManager:
    def __init__(self, db_client=None):
        self.db = db_client
        self.feedback_history = self._load_feedback_history()
        
        self.default_weights = {
            "skill_match": 0.5,
            "availability": 0.3,
            "growth_opportunity": 0.2
        }
        self.weights = self.default_weights.copy()
        self.user_preferences = {}
        self.project_patterns = {}       
        self.learning_rate = 0.05
        self._initialize_patterns()
    
    def _load_feedback_history(self) -> List[Dict]:
        """Load recent feedback history from database"""
        if self.db is not None:
            try:
                cutoff_date = datetime.now() - timedelta(days=180)
                feedback = list(self.db.RecommendationFeedback.find({
                    "timestamp": {"$gte": cutoff_date}
                }))
                logger.info(f"Loaded {len(feedback)} feedback records")
                return feedback
            except Exception as e:
                logger.error(f"Error loading feedback: {e}")
        return []
    
    def _initialize_patterns(self):
        """Initialize user and project patterns from historical feedback"""
        if not self.feedback_history:
            return
    
        user_feedback = defaultdict(list)
        project_feedback = defaultdict(list)
        
        for feedback in self.feedback_history:
            user_id = feedback.get("userId")
            project_id = feedback.get("projectId")
            
            if user_id:
                user_feedback[user_id].append(feedback)
            if project_id:
                project_feedback[project_id].append(feedback)
        
        for user_id, feedbacks in user_feedback.items():
            if len(feedbacks) >= 3:
                self.user_preferences[user_id] = self._extract_user_preferences(feedbacks)
        
        for project_id, feedbacks in project_feedback.items():
            if len(feedbacks) >= 3:
                self.project_patterns[project_id] = self._extract_project_patterns(feedbacks)
        
        logger.info(f"Initialized preferences for {len(self.user_preferences)} users and {len(self.project_patterns)} projects")
    
    def _extract_user_preferences(self, feedbacks: List[Dict]) -> Dict[str, Any]:
        """Extract user preference patterns from feedback history"""
        feedback_types = [f.get("feedback_type") for f in feedbacks if f.get("feedback_type")]
        ratings = [f.get("rating", 3) for f in feedbacks]
        
        type_counts = defaultdict(int)
        high_rating_types = defaultdict(int)
        
        for feedback in feedbacks:
            fb_type = feedback.get("feedback_type")
            rating = feedback.get("rating", 3)
            
            if fb_type:
                type_counts[fb_type] += 1
                if rating >= 4:
                    high_rating_types[fb_type] += 1
        
        preferences = {}
        for fb_type, count in type_counts.items():
            high_ratio = high_rating_types[fb_type] / count if count > 0 else 0
            preferences[fb_type] = {
                "frequency": count / len(feedbacks),
                "satisfaction": high_ratio,
                "weight_adjustment": (high_ratio - 0.5) * 0.2  
            }
        
        return {
            "preferences": preferences,
            "average_rating": sum(ratings) / len(ratings),
            "feedback_count": len(feedbacks),
            "consistency": self._calculate_consistency(feedbacks)
        }
    
    def _extract_project_patterns(self, feedbacks: List[Dict]) -> Dict[str, Any]:
        """Extract project-specific patterns from feedback"""
        ratings = [f.get("rating", 3) for f in feedbacks]
        feedback_types = [f.get("feedback_type") for f in feedbacks if f.get("feedback_type")]
        
        type_success = defaultdict(lambda: {"high": 0, "total": 0})
        
        for feedback in feedbacks:
            fb_type = feedback.get("feedback_type")
            rating = feedback.get("rating", 3)
            
            if fb_type:
                type_success[fb_type]["total"] += 1
                if rating >= 4:
                    type_success[fb_type]["high"] += 1
        
        success_rates = {}
        for fb_type, counts in type_success.items():
            if counts["total"] > 0:
                success_rates[fb_type] = counts["high"] / counts["total"]
        
        return {
            "average_rating": sum(ratings) / len(ratings),
            "success_rates": success_rates,
            "feedback_count": len(feedbacks),
            "dominant_factor": max(success_rates.items(), key=lambda x: x[1])[0] if success_rates else None
        }
    
    def _calculate_consistency(self, feedbacks: List[Dict]) -> float:
        """Calculate consistency of user feedback"""
        ratings = [f.get("rating", 3) for f in feedbacks]
        if len(ratings) < 2:
            return 1.0
        
        variance = np.var(ratings)
        return max(0.0, 1.0 - (variance / 4.0))  
    
    def get_personalized_weights(self, user_id: str, project_id: str) -> Dict[str, float]:
        """Get personalized weights based on user and project history"""
        weights = self.weights.copy()

        user_prefs = self.user_preferences.get(user_id)
        if user_prefs and user_prefs["consistency"] > 0.6:  
            weights = self._apply_user_preferences(weights, user_prefs)
        
        project_patterns = self.project_patterns.get(project_id)
        if project_patterns:
            weights = self._apply_project_patterns(weights, project_patterns)
        
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        
        return weights
    
    def _apply_user_preferences(self, weights: Dict[str, float], user_prefs: Dict[str, Any]) -> Dict[str, float]:
        """Apply user-specific preference adjustments"""
        preferences = user_prefs.get("preferences", {})
        
        for factor, pref_data in preferences.items():
            weight_key = self._map_feedback_type_to_weight(factor)
            if weight_key in weights:
                adjustment = pref_data.get("weight_adjustment", 0)
                weights[weight_key] += adjustment
                weights[weight_key] = max(0.1, min(0.8, weights[weight_key]))  
        
        return weights
    
    def _apply_project_patterns(self, weights: Dict[str, float], project_patterns: Dict[str, Any]) -> Dict[str, float]:
        """Apply project-specific pattern adjustments"""
        dominant_factor = project_patterns.get("dominant_factor")
        success_rates = project_patterns.get("success_rates", {})
        
        if dominant_factor and dominant_factor in success_rates:
            success_rate = success_rates[dominant_factor]
            if success_rate > 0.7:  
                weight_key = self._map_feedback_type_to_weight(dominant_factor)
                if weight_key in weights:
                    boost = 0.1 * (success_rate - 0.5) 
                    weights[weight_key] += boost
                    weights[weight_key] = max(0.1, min(0.7, weights[weight_key]))
        
        return weights
    
    def _map_feedback_type_to_weight(self, feedback_type: str) -> str:
        """Map feedback type to weight category"""
        mapping = {
            "skill_match": "skill_match",
            "skills": "skill_match",
            "availability": "availability",
            "schedule": "availability",
            "growth": "growth_opportunity",
            "learning": "growth_opportunity",
            "development": "growth_opportunity"
        }
        return mapping.get(feedback_type.lower(), "skill_match")
    
    def process_feedback(self, feedback_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process and store feedback with enhanced learning"""
        feedback_data["timestamp"] = datetime.now()

        if self.db is not None:
            try:
                result = self.db.RecommendationFeedback.insert_one(feedback_data)
                feedback_data["_id"] = result.inserted_id
            except Exception as e:
                logger.error(f"Error storing feedback: {e}")
        
        self.feedback_history.append(feedback_data)
        
        self._apply_immediate_learning(feedback_data)
        
        user_id = feedback_data.get("userId")
        if user_id:
            self._update_user_preferences(user_id)
        
        project_id = feedback_data.get("projectId")
        if project_id:
            self._update_project_patterns(project_id)
        
        return {
            "status": "Feedback processed and patterns updated",
            "updated_weights": self.weights,
            "user_pattern_updated": user_id in self.user_preferences,
            "project_pattern_updated": project_id in self.project_patterns
        }
    
    def _apply_immediate_learning(self, feedback_data: Dict[str, Any]):
        """Apply immediate learning from feedback"""
        rating = feedback_data.get("rating", 3)
        feedback_type = feedback_data.get("feedback_type")
        
        if not feedback_type or rating == 3:  
            return
        
        weight_key = self._map_feedback_type_to_weight(feedback_type)
        if weight_key not in self.weights:
            return

        if rating >= 4:
            adjustment = self.learning_rate * (rating - 3) / 2  
        elif rating <= 2:
            adjustment = -self.learning_rate * (3 - rating) / 2  
        else:
            adjustment = 0
        
        old_weight = self.weights[weight_key]
        self.weights[weight_key] += adjustment
        self.weights[weight_key] = max(0.1, min(0.7, self.weights[weight_key]))
        
        self._rebalance_weights()
        
        logger.info(f"Adjusted {weight_key} weight from {old_weight:.3f} to {self.weights[weight_key]:.3f} based on rating {rating}")
    
    def _rebalance_weights(self):
        """Ensure weights sum to 1.0 after adjustments"""
        total = sum(self.weights.values())
        if total > 0:
            for key in self.weights:
                self.weights[key] /= total
    
    def _update_user_preferences(self, user_id: str):
        """Update user preferences based on recent feedback"""
        user_feedbacks = [f for f in self.feedback_history if f.get("userId") == user_id]
        
        if len(user_feedbacks) >= 3:
            self.user_preferences[user_id] = self._extract_user_preferences(user_feedbacks)
    
    def _update_project_patterns(self, project_id: str):
        """Update project patterns based on recent feedback"""
        project_feedbacks = [f for f in self.feedback_history if f.get("projectId") == project_id]
        
        if len(project_feedbacks) >= 3:
            self.project_patterns[project_id] = self._extract_project_patterns(project_feedbacks)
    
    def get_feedback_analytics(self) -> Dict[str, Any]:
        """Get analytics on feedback patterns and system performance"""
        if not self.feedback_history:
            return {"message": "No feedback data available"}
        
        ratings = [f.get("rating", 3) for f in self.feedback_history]
        feedback_types = [f.get("feedback_type") for f in self.feedback_history if f.get("feedback_type")]
        
        recent_cutoff = datetime.now() - timedelta(days=30)
        recent_feedback = [f for f in self.feedback_history if f.get("timestamp", datetime.min) >= recent_cutoff]
        recent_ratings = [f.get("rating", 3) for f in recent_feedback]
        
        rating_trend = "stable"
        if len(recent_ratings) >= 5 and len(ratings) >= 10:
            recent_avg = sum(recent_ratings) / len(recent_ratings)
            overall_avg = sum(ratings) / len(ratings)
            
            if recent_avg > overall_avg + 0.2:
                rating_trend = "improving"
            elif recent_avg < overall_avg - 0.2:
                rating_trend = "declining"
        
        return {
            "total_feedback": len(self.feedback_history),
            "average_rating": round(sum(ratings) / len(ratings), 2),
            "recent_average_rating": round(sum(recent_ratings) / len(recent_ratings), 2) if recent_ratings else 0,
            "rating_trend": rating_trend,
            "feedback_type_distribution": dict(defaultdict(int, 
                {ft: feedback_types.count(ft) for ft in set(feedback_types)})),
            "current_weights": {k: round(v, 3) for k, v in self.weights.items()},
            "users_with_patterns": len(self.user_preferences),
            "projects_with_patterns": len(self.project_patterns),
            "system_learning_active": len(recent_feedback) > 0
        }
    
    def reset_weights_to_default(self):
        """Reset weights to default values"""
        self.weights = self.default_weights.copy()
        logger.info("Weights reset to default values")
    
    def export_feedback_data(self) -> Dict[str, Any]:
        """Export feedback data for analysis"""
        return {
            "feedback_history": self.feedback_history,
            "user_preferences": self.user_preferences,
            "project_patterns": self.project_patterns,
            "current_weights": self.weights,
            "export_timestamp": datetime.now()
        }