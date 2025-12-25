"""
FastAPI server compatible with OpenAI API and Ollama models.

This is the main entry point for the application.
All route logic is organized in separate modules for better maintainability.
"""
import os
from fastapi import FastAPI
from datetime import datetime
from fastapi.staticfiles import StaticFiles

from config import settings
from routes import openai_router, android_router, manage_doc_router
import dotenv

dotenv.load_dotenv("../.env")
print(os.getenv("OLLAMA_BASE_URL"))
def create_app() -> FastAPI:
    """Create and configure the FastAPI application
    
    Returns:
        Configured FastAPI application instance
    """
    # Validate configuration
    settings.validate()
    
    # Initialize FastAPI app
    app = FastAPI(
        title=settings.API_TITLE,
        description=settings.API_DESCRIPTION,
        version=settings.API_VERSION,
    )
    
    # Health check endpoint
    @app.get("/health")
    async def health():
        """Health check endpoint"""
        return {"status": "ok", "timestamp": datetime.now().isoformat()}
    
    # Root endpoint with API info
    @app.get("/")
    async def root():
        """Root endpoint with API info"""
        return {
            "name": settings.API_TITLE,
            "version": settings.API_VERSION,
            "description": settings.API_DESCRIPTION,
            "docs": "/docs",
            "endpoints": {
                "health": "/health",
                "models": "/v1/models",
                "chat_completions": "/v1/chat/completions",
                "completions": "/v1/completions",
            },
        }
    
    # Include OpenAI API routes
    app.include_router(openai_router)
    app.include_router(android_router)
    app.include_router(manage_doc_router)

    # Mount static files (UI)
    static_dir = os.path.join(os.path.dirname(__file__), 'static')
    if os.path.isdir(static_dir):
        app.mount('/static', StaticFiles(directory=static_dir), name='static')
    
    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
