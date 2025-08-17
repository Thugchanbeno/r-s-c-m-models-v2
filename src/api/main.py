"""
Main FastAPI application for the QRSCM API.
"""
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager
import pymongo
from bson import ObjectId
import time

from src.config import settings
from src.utils.logger import logger
from src.utils.mongodb_client import get_db_client
from src.core.enhanced_skill_extractor import EnhancedSkillExtractor
from src.recommender.enhanced_recommender import EnhancedRecommender
from src.recommender.services.entity_extraction_service import EntityExtractionService
from src.recommender.exceptions import ValidationError, ResourceNotFoundError, DatabaseError

# Pydantic Models for API Requests 
class TextInput(BaseModel):
    text: str
    threshold: Optional[float] = Field(0.0, ge=0.0, le=1.0)
    confidence_threshold: Optional[float] = Field(0.8, ge=0.0, le=1.0)

class UserProjectInput(BaseModel):
    id: str
    limit: Optional[int] = Field(10, ge=1, le=50)
    diversity_weight: Optional[float] = Field(0.1, ge=0.0, le=1.0)
    exclude_allocated_users: Optional[bool] = True

class SkillRecommendationInput(BaseModel):
    userId: str
    limit: Optional[int] = Field(10, ge=1, le=50)
    strategy: Optional[str] = Field("balanced", description="balanced, growth, or demand")

class FeedbackInput(BaseModel):
    userId: str
    projectId: str
    recommendationType: str = Field(..., description="Either 'project' or 'user'")
    rating: bool = Field(..., description="True for thumbs up, False for thumbs down")
    comments: Optional[str] = None

# Logging Middleware 
class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        # Log request
        logger.info(f"Request: {request.method} {request.url}")
        
        response = await call_next(request)
        
        # Log response
        process_time = time.time() - start_time
        logger.info(f"Response: {response.status_code} - {process_time:.3f}s")
        
        return response

#  Application Lifecycle (Startup and Shutdown) 

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles application startup and shutdown events."""
    logger.info("Application startup...")
    
    db_client = get_db_client()
    db = db_client[settings.mongodb_db]
    
    # 1. Initialize the skill extractor (for project descriptions and skill extraction)
    logger.info(f"Loading skill model from: {settings.skill_model_base_path}")
    skill_extractor = EnhancedSkillExtractor(db, model_base_path=settings.skill_model_base_path)
    
    # 2. Initialize the CV entity extraction service (for CV processing)
    logger.info(f"Loading CV entity model from: {settings.cv_model_base_path}")
    entity_service = EntityExtractionService(settings.cv_model_base_path)
    
    # 3. Store services in app state
    app.state.db_client = db_client
    app.state.db = db
    app.state.recommender = EnhancedRecommender(db, skill_extractor)
    app.state.entity_extractor = entity_service
    
    logger.info("Core services initialized successfully with both models.")
    yield
    
    logger.info("Application shutdown...")
    if hasattr(app.state, "db_client") and app.state.db_client:
        app.state.db_client.close()
        logger.info("MongoDB connection closed.")

#  FastAPI App Initialization 
app = FastAPI(
    title="Qhala RSCM API",
    description="NLP & Recommender Microservice with dual model support",
    version="3.0.0",
    lifespan=lifespan
)

# Add logging middleware
app.add_middleware(LoggingMiddleware)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://r-s-c-m.vercel.app/"] if settings.debug else ["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

#  Global Exception Handler 
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception handler caught: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc) if settings.debug else "An unexpected error occurred",
            "path": str(request.url)
        }
    )

#  Dependencies for Endpoints 
def get_recommender(request: Request) -> EnhancedRecommender:
    if not hasattr(request.app.state, 'recommender'):
        raise HTTPException(status_code=503, detail="Services are not available.")
    return request.app.state.recommender

def get_entity_extractor(request: Request) -> EntityExtractionService:
    if not hasattr(request.app.state, 'entity_extractor'):
        raise HTTPException(status_code=503, detail="Services are not available.")
    return request.app.state.entity_extractor

#  API Endpoints 
@app.get("/", tags=["Health"])
async def root():
    return {"status": "online", "version": app.version, "timestamp": datetime.now().isoformat()}

@app.get("/health", tags=["Health"])
async def health_check(request: Request):
    try:
        # Check database
        request.app.state.db.command("ping")
        
        # Check models
        skill_extractor = request.app.state.recommender.skill_extractor
        cv_extractor = request.app.state.entity_extractor.extractor
        
        model_status = {
            "skill_model": bool(skill_extractor.hf_model),
            "cv_model": bool(cv_extractor.hf_model),
            "sentence_transformer": bool(skill_extractor.st_model)
        }
        
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "database": "connected",
            "models": model_status,
            "version": app.version
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {e}")

#  DEBUG ENDPOINTS 
@app.get("/debug/model-info", tags=["Debug"])
async def get_model_info(recommender: EnhancedRecommender = Depends(get_recommender)):
    """Debug endpoint to check model information"""
    try:
        skill_info = recommender.skill_extractor.get_model_info()
        return {
            "skill_model": skill_info,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Debug model info error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/debug/cv-model-info", tags=["Debug"])
async def get_cv_model_info(extractor: EntityExtractionService = Depends(get_entity_extractor)):
    """Debug endpoint to check CV model information"""
    try:
        cv_info = extractor.get_model_info()
        return {
            "cv_model": cv_info,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Debug CV model info error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/debug/raw-entities", tags=["Debug"])
async def get_raw_entities(data: TextInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Debug endpoint to see raw entity predictions from skill model"""
    try:
        raw_entities = recommender.skill_extractor._predict_raw_entities(data.text)
        return {
            "raw_entities": raw_entities,
            "text": data.text,
            "model_labels": recommender.skill_extractor.id_to_label,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Debug raw entities error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/debug/cv-raw-entities", tags=["Debug"])
async def get_cv_raw_entities(data: TextInput, extractor: EntityExtractionService = Depends(get_entity_extractor)):
    """Debug endpoint to see raw entity predictions from CV model"""
    try:
        raw_entities = extractor.cv_extractor._predict_raw_entities(data.text)
        return {
            "raw_entities": raw_entities,
            "text": data.text,
            "model_labels": extractor.cv_extractor.id_to_label,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Debug CV raw entities error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/debug/all-entities", tags=["Debug"])
async def get_all_entities(data: TextInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Debug endpoint to see all entities grouped by label"""
    try:
        all_entities = recommender.skill_extractor.extract_all_entities(data.text)
        return {
            "grouped_entities": all_entities,
            "text": data.text,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Debug all entities error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

#  MAIN API ENDPOINTS 
@app.post("/extract-skills", tags=["Skills"])
async def extract_skills(data: TextInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    """
    Extracts and normalizes ONLY skills from text (for project descriptions).
    This uses the original, skill-focused NER model.
    """
    try:
        logger.info(f"Skill extraction request: text length={len(data.text)}, threshold={data.threshold}")
        
        skills = recommender.skill_extractor.extract_skills(
            data.text, data.threshold, data.confidence_threshold
        )
        
        logger.info(f"Skill extraction result: {len(skills)} skills found")
        return {"extracted_skills": skills}
    except Exception as e:
        logger.error(f"Skill extraction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Skill extraction failed.")

@app.post("/nlp/extract-entities", tags=["NLP"])
async def extract_entities_from_cv(data: TextInput, extractor: EntityExtractionService = Depends(get_entity_extractor)):
    """
    Extracts a full suite of entities (skills, name, email, etc.) from CV text.
    This uses the new, powerful CV-trained NER model.
    """
    try:
        logger.info(f"CV entity extraction request: text length={len(data.text)}")
        
        result = extractor.extract_entities_from_cv_text(data.text)
        
        logger.info(f"CV entity extraction completed successfully")
        return result
    except Exception as e:
        logger.error(f"CV entity extraction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Entity extraction failed.")

@app.post("/recommend/users-for-project", tags=["Recommendations"])
async def recommend_users_for_project(data: UserProjectInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Recommend users for a project, with optional allocation filtering"""
    try:
        logger.info(f"User recommendation request: project_id={data.id}, limit={data.limit}")
        
        recommendations = recommender.recommend_users_for_project(
            project_id=data.id,
            limit=data.limit,
            diversity_weight=data.diversity_weight
        )
        
        logger.info(f"User recommendations completed: {len(recommendations)} users")
        return {"recommendations": recommendations}
    except (ValidationError, ResourceNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"User recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error.")

@app.get("/recommendations/projects/{user_id}", tags=["Recommendations"])
async def get_project_recommendations(user_id: str, limit: int = 10, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Get recommended projects for a user"""
    try:
        logger.info(f"Project recommendation request: user_id={user_id}, limit={limit}")
        
        recommendations = recommender.recommend_projects_for_user(user_id, limit=limit)
        
        logger.info(f"Project recommendations completed: {len(recommendations)} projects")
        return {"recommendations": recommendations}
    except (ValidationError, ResourceNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting project recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recommendations/skills", tags=["Recommendations"])
async def get_skill_recommendations(data: SkillRecommendationInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Get personalized skill recommendations for a user"""
    try:
        logger.info(f"Skill recommendation request: user_id={data.userId}, strategy={data.strategy}")
        
        recommendations = recommender.recommend_skills_for_user(
            data.userId,
            limit=data.limit,
            strategy=data.strategy,
        )
        
        logger.info(f"Skill recommendations completed: {len(recommendations)} skills")
        return {"recommendations": recommendations}
    except (ValidationError, ResourceNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error generating skill recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback", tags=["Feedback"])
async def submit_recommendation_feedback(feedback: FeedbackInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Submit feedback for a recommendation"""
    try:
        logger.info(f"Feedback submission: user={feedback.userId}, project={feedback.projectId}, rating={feedback.rating}")
        
        result = recommender.process_feedback(
            {
                "userId": feedback.userId,
                "projectId": feedback.projectId,
                "type": feedback.recommendationType,
                "rating": 1 if feedback.rating else 0,
                "comments": feedback.comments,
            }
        )
        return {"status": "success", "message": "Feedback processed", "impact": result}
    except Exception as e:
        logger.error(f"Error processing feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/skills/trending", tags=["Skills"])
async def get_trending_skills(limit: int = 10, category: Optional[str] = None, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Get trending skills based on project requirements"""
    try:
        trending = recommender.get_trending_skills(limit=limit, category=category)
        return {"trending": trending}
    except Exception as e:
        logger.error(f"Error fetching trending skills: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/explanations/match/{user_id}/{project_id}", tags=["Explanations"])
async def get_match_explanation(user_id: str, project_id: str, recommender: EnhancedRecommender = Depends(get_recommender)):
    """Get detailed explanation for a user-project match"""
    try:
        explanation = recommender.generate_detailed_match_explanation(user_id, project_id)
        return {"explanation": explanation}
    except (ValidationError, ResourceNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error generating match explanation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

#  Custom OpenAPI 
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    
    from fastapi.openapi.utils import get_openapi
    
    openapi_schema = get_openapi(
        title="Qhala RSCM API",
        version="3.0.0",
        description="NLP & Recommender Microservice with dual model support and comprehensive debugging",
        routes=app.routes,
    )
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi