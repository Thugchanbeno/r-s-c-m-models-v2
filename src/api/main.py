"""
Main FastAPI application for QRSCM Models
"""
from fastapi import FastAPI, HTTPException, Depends, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager
import pymongo
from bson import ObjectId

from src.config import settings
from src.core.enhanced_skill_extractor import EnhancedSkillExtractor
from src.recommender.enhanced_recommender import EnhancedRecommender
from src.recommender.exceptions import (
    ValidationError,
    ResourceNotFoundError,
    DatabaseError,
)
from src.utils.logger import logger


# Custom Security Headers Middleware
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers.update(
            {
                "X-Frame-Options": "DENY",
                "X-Content-Type-Options": "nosniff",
                "X-XSS-Protection": "1; mode=block",
                "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
                "Content-Security-Policy": "default-src 'self'",
                "Referrer-Policy": "strict-origin-when-cross-origin",
            }
        )
        return response


# Pydantic Models
class FeedbackInput(BaseModel):
    userId: str
    projectId: str
    recommendationType: str = Field(
        ..., description="Either 'project' or 'user'"
    )
    rating: bool = Field(
        ..., description="True for thumbs up, False for thumbs down"
    )
    comments: Optional[str] = None


class SkillRecommendationInput(BaseModel):
    userId: str
    limit: Optional[int] = Field(10, ge=1, le=50)
    strategy: Optional[str] = Field(
        "balanced", description="balanced, growth, or demand"
    )


class UserProjectInput(BaseModel):
    id: str
    limit: Optional[int] = Field(10, ge=1, le=50)
    diversity_weight: Optional[float] = Field(0.1, ge=0.0, le=1.0)
    exclude_allocated_users: Optional[bool] = True


class TextInput(BaseModel):
    text: str
    threshold: Optional[float] = Field(0.0, ge=0.0, le=1.0)
    confidence_threshold: Optional[float] = Field(0.8, ge=0.0, le=1.0)


# Application Lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management"""
    client = None
    try:
        # This logic mirrors your original api.py startup
        client = pymongo.MongoClient(settings.mongodb_uri)
        client.admin.command("ping")
        db = client[settings.mongodb_db]
        logger.info(f"Successfully connected to MongoDB: {settings.mongodb_db}")

        skill_extractor = EnhancedSkillExtractor(
            db, model_base_path=settings.model_base_path
        )
        recommender = EnhancedRecommender(db, skill_extractor)

        app.state.client = client
        app.state.db = db
        app.state.skill_extractor = skill_extractor
        app.state.recommender = recommender
        logger.info("Core services initialized successfully")
        yield
    except Exception as e:
        logger.error(f"Startup error: {str(e)}", exc_info=True)
        if client:
            client.close()
        raise
    finally:
        if hasattr(app.state, "client") and app.state.client:
            app.state.client.close()
            logger.info("MongoDB connection closed")


# FastAPI app initialization
app = FastAPI(
    title="Qhala RSCM API",
    description="Resource and Skill Capacity Management API",
    version="2.4.0",  # Updated version
    lifespan=lifespan,
)

# Add security headers middleware
app.add_middleware(SecurityHeadersMiddleware)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-frontend-domain.com", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependencies
def get_services(request: Request) -> Dict[str, Any]:
    """Get application services from state"""
    if (
        not hasattr(request.app.state, "db")
        or not hasattr(request.app.state, "skill_extractor")
        or not hasattr(request.app.state, "recommender")
    ):
        logger.error("Core services not fully initialized")
        raise HTTPException(status_code=503, detail="Services unavailable")
    return {
        "db": request.app.state.db,
        "skill_extractor": request.app.state.skill_extractor,
        "recommender": request.app.state.recommender,
    }


# Routes
@app.get("/")
async def root():
    return {"status": "online", "version": app.version, "title": app.title}


@app.get("/health", tags=["Health"])
async def health_check(services: dict = Depends(get_services)):
    """Health check endpoint"""
    try:
        services["db"].command("ping")
        skill_extractor = services["skill_extractor"]
        recommender = services["recommender"]

        return {
            "status": "healthy",
            "database": "connected",
            "models": {
                "skill_extractor": "loaded"
                if skill_extractor.hf_model
                else "not_loaded",
                "recommender": "loaded",
            },
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=503, detail="Service unhealthy")


@app.post("/extract-skills", tags=["Skills Extraction"])
async def extract_skills_from_text_endpoint(
    input_data: TextInput, services: dict = Depends(get_services)
):
    """Extract skills from text description"""
    logger.info(f"Processing skill extraction request")
    try:
        skill_extractor: EnhancedSkillExtractor = services["skill_extractor"]
        extracted_skills = skill_extractor.extract_skills(
            text=input_data.text,
            threshold=input_data.threshold,
            confidence_threshold=input_data.confidence_threshold,
        )
        return {"extracted_skills": extracted_skills}
    except Exception as e:
        logger.error(f"Skill extraction error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Extraction failed")


@app.post("/recommend/users-for-project", tags=["Recommendations"])
async def recommend_users_for_project(
    input_data: UserProjectInput, services: dict = Depends(get_services)
):
    """Recommend users for a project, with optional allocation filtering"""
    project_id_str = input_data.id
    try:
        recommender: EnhancedRecommender = services["recommender"]
        db = services["db"]

        allocated_users = []
        if (
            input_data.exclude_allocated_users
            and ObjectId.is_valid(project_id_str)
        ):
            allocated_users = [
                str(alloc["userId"])
                for alloc in db.allocations.find(
                    {"projectId": ObjectId(project_id_str)}, {"userId": 1}
                )
                if alloc.get("userId")
            ]

        recommendations = recommender.recommend_users_for_project(
            project_id=project_id_str,
            limit=input_data.limit,
            diversity_weight=input_data.diversity_weight,
        )

        if input_data.exclude_allocated_users and allocated_users:
            recommendations = [
                rec
                for rec in recommendations
                if rec.get("userId") not in allocated_users
            ][: input_data.limit]

        return {"recommendations": recommendations}

    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ResourceNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Recommendation error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal error")


@app.get("/analytics/recommendations", tags=["Analytics"])
async def get_recommendation_analytics(
    timeframe: Optional[str] = "30d", services: dict = Depends(get_services)
) -> Dict[str, Any]:
    """Get analytics about system recommendations and their effectiveness"""
    try:
        recommender: EnhancedRecommender = services["recommender"]
        analytics = recommender.feedback_manager.get_feedback_analytics()
        return {
            "systemPerformance": analytics,
            "timeframe": timeframe,
            "lastUpdated": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error(f"Error fetching recommendation analytics: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommendations/skills", tags=["Recommendations"])
async def get_skill_recommendations(
    input_data: SkillRecommendationInput, services: dict = Depends(get_services)
) -> Dict[str, Any]:
    """Get personalized skill recommendations for a user"""
    try:
        recommender: EnhancedRecommender = services["recommender"]
        recommendations = recommender.recommend_skills_for_user(
            input_data.userId,
            limit=input_data.limit,
            strategy=input_data.strategy,
        )

        explanation = recommender.generate_skill_recommendations_explanation(
            input_data.userId, recommendations
        )

        return {
            "recommendations": recommendations,
            "explanation": explanation,
            "metadata": {
                "strategy": input_data.strategy,
                "generatedAt": datetime.now().isoformat(),
            },
        }
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ResourceNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error generating skill recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/recommendations/projects/{user_id}", tags=["Recommendations"])
async def get_project_recommendations(
    user_id: str,
    limit: Optional[int] = 10,
    include_explanations: Optional[bool] = True, # Note: This param was in old code but not used
    services: dict = Depends(get_services),
) -> Dict[str, Any]:
    """Get recommended projects for a user"""
    try:
        recommender: EnhancedRecommender = services["recommender"]
        # The old service didn't use include_explanations, so we match that.
        recommendations = recommender.recommend_projects_for_user(
            user_id, limit=limit
        )

        return {
            "userId": user_id,
            "recommendations": recommendations,
            "metadata": {
                "generatedAt": datetime.now().isoformat(),
                "totalProjects": len(recommendations),
            },
        }
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ResourceNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting project recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback", tags=["Feedback"])
async def submit_recommendation_feedback(
    feedback: FeedbackInput, services: dict = Depends(get_services)
) -> Dict[str, Any]:
    """Submit feedback for a recommendation"""
    try:
        recommender: EnhancedRecommender = services["recommender"]
        result = recommender.process_feedback(
            {
                "userId": feedback.userId,
                "projectId": feedback.projectId,
                "type": feedback.recommendationType,
                "rating": 1 if feedback.rating else 0,
                "comments": feedback.comments,
                "timestamp": datetime.now(),
            }
        )

        return {
            "status": "success",
            "message": "Feedback processed successfully",
            "impact": result,
        }
    except Exception as e:
        logger.error(f"Error processing feedback: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/skills/trending", tags=["Skills"])
async def get_trending_skills(
    timeframe: Optional[str] = "30d",
    limit: Optional[int] = 10,
    category: Optional[str] = None,
    services: dict = Depends(get_services),
) -> Dict[str, Any]:
    """Get trending skills based on project requirements and user interests"""
    try:
        recommender: EnhancedRecommender = services["recommender"]
        trending = recommender.get_trending_skills(
            timeframe=timeframe, limit=limit, category=category
        )

        return {
            "trending": trending,
            "metadata": {
                "timeframe": timeframe,
                "category": category,
                "generatedAt": datetime.now().isoformat(),
            },
        }
    except Exception as e:
        logger.error(f"Error fetching trending skills: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/explanations/match/{user_id}/{project_id}", tags=["Explanations"])
async def get_match_explanation(
    user_id: str, project_id: str, services: dict = Depends(get_services)
) -> Dict[str, Any]:
    """Get detailed explanation for a user-project match"""
    try:
        recommender: EnhancedRecommender = services["recommender"]
        explanation = recommender.generate_detailed_match_explanation(
            user_id, project_id
        )

        return {
            "userId": user_id,
            "projectId": project_id,
            "explanation": explanation,
            "generatedAt": datetime.now().isoformat(),
        }
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ResourceNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error generating match explanation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )