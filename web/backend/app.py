#!/usr/bin/env python3
"""
FastAPI Backend for Virtual Glasses Try-On Platform

Provides REST API endpoints for:
- Listing available glasses styles
- Getting glasses preview images
- Processing photos with glasses overlay
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from routes import glasses, tryon

# Initialize FastAPI app
app = FastAPI(
    title="Virtual Glasses Try-On API",
    description="Apply glasses overlays to photos using facial landmark detection",
    version="1.0.0"
)

# Add CORS middleware for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include route modules
app.include_router(glasses.router)
app.include_router(tryon.router)

# Health check endpoint
@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    return {
        "status": "ok",
        "message": "Virtual Glasses Try-On API is running"
    }

# Root endpoint
@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "name": "Virtual Glasses Try-On API",
        "version": "1.0.0",
        "endpoints": {
            "glasses": "/api/glasses",
            "tryon": "/api/tryon",
            "health": "/health",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
