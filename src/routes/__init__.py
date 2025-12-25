"""
OpenAI-compatible API routes.

This module provides all OpenAI-compatible API endpoints through the openai module.
"""

from .openai import router as openai_router
from .android import router as android_router
from .manage_doc import router as manage_doc_router


__all__ = ["openai_router", "android_router", "manage_doc_router"]

