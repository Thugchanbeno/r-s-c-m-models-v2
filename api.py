"""
Main FastAPI application for the QRSCM API.
"""
from fastapi import FastAPI, HTTPException, Depends, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager
from bson import ObjectId

# Import core components from the src directory
from src.config import settings
from src.utils.logger import logger
from src.utils.mongodb_client import get_db_client
from src.core.enhanced_skill_extractor import EnhancedSkillExtractor
from src.recommender.enhanced_recommender import EnhancedRecommender
from src.recommender.exceptions import ValidationError, ResourceNotFoundError, DatabaseError

# --- Pydantic Models for API Requests ---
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

# --- Application Lifecycle (Startup and Shutdown) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles application startup and shutdown events."""
    logger.info("Application startup...")
    
    # Initialize database and services
    app.state.db_client = get_db_client()
    app.state.db = app.state.db_client[settings.mongodb_db]
    
    logger.info("Initializing Skill Extractor...")
    app.state.skill_extractor = EnhancedSkillExtractor(app.state.db)
    
    logger.info("Initializing Recommender...")
    app.state.recommender = EnhancedRecommender(app.state.db, app.state.skill_extractor)
    
    logger.info("Core services initialized successfully.")
    yield
    
    # Shutdown logic
    logger.info("Application shutdown...")
    if hasattr(app.state, "db_client") and app.state.db_client:
        app.state.db_client.close()
        logger.info("MongoDB connection closed.")

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Qhala RSCM API",
    description="Resource and Skill Capacity Management API",
    version="3.0.0",
    lifespan=lifespan
)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or specify your frontend domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Dependencies for Endpoints ---
def get_recommender(request: Request) -> EnhancedRecommender:
    """Dependency to get the recommender instance."""
    if not hasattr(request.app.state, 'recommender'):
        raise HTTPException(status_code=503, detail="Services are not available.")
    return request.app.state.recommender

# --- API Endpoints ---
@app.get("/", tags=["Health"])
async def root():
    return {"status": "online", "version": app.version}

@app.get("/health", tags=["Health"])
async def health_check(recommender: EnhancedRecommender = Depends(get_recommender)):
    try:
        # Check DB connection
        recommender.db.command("ping")
        # Check if models are loaded
        if not recommender.skill_extractor.st_model:
            raise ModelError("SentenceTransformer not loaded.")
        return {"status": "healthy", "database": "connected", "models": "loaded"}
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {e}")

@app.post("/extract-skills", tags=["Skills"])
async def extract_skills(data: TextInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    try:
        skills = recommender.skill_extractor.extract_skills(
            data.text, data.threshold, data.confidence_threshold
        )
        return {"extracted_skills": skills}
    except Exception as e:
        logger.error(f"Skill extraction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Skill extraction failed.")

@app.post("/recommend/users-for-project", tags=["Recommendations"])
async def recommend_users(data: UserProjectInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    try:
        recommendations = recommender.recommend_users_for_project(
            project_id=data.id,
            limit=data.limit,
            diversity_weight=data.diversity_weight
        )
        # Note: Allocation filtering logic can be added here or in the service
        return {"recommendations": recommendations}
    except (ValidationError, ResourceNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"User recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error.")

@app.get("/recommend/projects-for-user/{user_id}", tags=["Recommendations"])
async def recommend_projects(user_id: str, limit: int = 10, recommender: EnhancedRecommender = Depends(get_recommender)):
    try:
        recommendations = recommender.recommend_projects_for_user(user_id, limit)
        return {"recommendations": recommendations}
    except (ValidationError, ResourceNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Project recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error.")

@app.post("/recommend/skills-for-user", tags=["Recommendations"])
async def recommend_skills(data: SkillRecommendationInput, recommender: EnhancedRecommender = Depends(get_recommender)):
    try:
        recommendations = recommender.recommend_skills_for_user(
            data.userId, data.limit, data.strategy
        )
        return {"recommendations": recommendations}
    except (ValidationError, ResourceNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Skill recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error.")

# --- Main Execution Block ---
if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting Uvicorn server on {settings.api_host}:{settings.api_port}")
    uvicorn.run(
        "api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )