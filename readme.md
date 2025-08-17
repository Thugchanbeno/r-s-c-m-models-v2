# Qhala RSCM API (v3.0)

This repository contains the backend API for the Qhala Resource and Skill Capacity Management (RSCM) system. It provides endpoints for NLP-based skill extraction, intelligent user-project recommendations, and adaptive feedback processing.

This version represents a complete, structured rebuild of the original application to ensure stability, maintainability, and adherence to modern Python development best practices.

## Table of Contents

1.  [Project History & Rebuild Rationale](#project-history--rebuild-rationale)
2.  [Key Architectural Decisions](#key-architectural-decisions)
3.  [Project Structure](#project-structure)
4.  [Setup and Installation](#setup-and-installation)
5.  [Database Seeding](#database-seeding)
6.  [Running the Application](#running-the-application)
7.  [Testing and Quality Assurance](#testing-and-quality-assurance)
8.  [Core Components Deep Dive](#core-components-deep-dive)
9.  [API Endpoints Overview](#api-endpoints-overview)
10. [Future Improvements](#future-improvements)

---

## Project History & Rebuild Rationale

The original project, while functional, encountered significant stability issues after its virtual environment was recreated. This led to a "loss of coherence," primarily manifesting as `ModuleNotFoundError` and other import-related errors. The root cause was a mismatch between the project's execution context and its internal import paths.

To resolve these foundational issues permanently and prevent future occurrences, we made the strategic decision to rebuild the application from the ground up.

**The goals of this rebuild were:**

- ✅ **Stability:** Create a robust structure where imports work reliably regardless of the execution method.
- ✅ **Maintainability:** Organize code into logical, decoupled modules that are easy to understand and modify.
- ✅ **Best Practices:** Implement standard Python project conventions, including centralized configuration, dependency injection, and comprehensive testing.
- ✅ **Clear Documentation:** Document the setup, architecture, and operational procedures for future reference.

---

## Key Architectural Decisions

During the rebuild, we implemented several key architectural patterns:

- **Centralized `src` Layout:** All core application logic resides within the `src` directory, creating a clean separation between the application code and project configuration files (like `requirements.txt`, `api.py`, etc.).
- **Root-Level Entry Point (`api.py`):** The main FastAPI application file is placed at the project root. This simplifies running the application and is standard practice for deployment with tools like Gunicorn or Uvicorn.
- **Centralized Configuration (`src/config.py`):** All environment-dependent settings (database URIs, model paths, API ports) are managed in one place, loaded from a `.env` file. This prevents hardcoded values and makes configuration for different environments (development, production) trivial.
- **Dependency Injection (FastAPI `Depends`):** We leverage FastAPI's dependency injection system to provide services (like the `EnhancedRecommender`) to our API endpoints. This makes the code cleaner, easier to test, and decouples the web layer from the business logic.
- **Modular Service Layer:** The recommendation logic is broken down into distinct services (`UserRecommendationService`, `ProjectRecommendationService`, etc.), each with a single responsibility. These are orchestrated by the `EnhancedRecommender` class.
- **Step-by-Step Testing:** The entire rebuild was performed incrementally, with dedicated test scripts (`test_setup.py`, `test_database.py`, etc.) at each stage to validate every component before proceeding.

---

## Project Structure

The project follows a standard, scalable structure:
