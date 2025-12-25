"""
OpenAI-compatible API routes combining models, chat completions, and text completions.
"""
import os
import json
import uuid
import time
from typing import Generator

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
import httpx

from services.openai import stream_response
from services.rag import init_rag
from models.openaiapi import (
    ChatCompletionRequest,
    CompletionResponse,
    CompletionChoice,
    Model,
    ModelListResponse,
)
# from services import ollama_service
from config import settings
from datetime import datetime
from langchain_ollama import ChatOllama

from services.rag import init_rag

# Create router for OpenAI-compatible endpoints
router = APIRouter(prefix="/v1", tags=["OpenAI Compatible"])
rag = init_rag()
@router.get("/models")
async def list_models() -> ModelListResponse:
    """
    List available models from Ollama.
    Compatible with OpenAI's /v1/models endpoint.
    """
    try:
        models_data = {
        "object": "list",
        "data": [
            {"id": "IsIran AI", "object": "model", "created": int(datetime.now().timestamp()), "owned_by": "IsIran"},
            {"id": "IsIran AI RAG", "object": "model", "created": int(datetime.now().timestamp()), "owned_by": "IsIran"},
        ],
    }
        
        models = []
        for model_data in models_data["data"]:
            model = Model(
                id=model_data.get("id", "unknown"),
                object="model",
                created=int(time.time()),
                owned_by="ollama",
                permission=[],
                root=model_data.get("id", "unknown"),
                parent=None,
            )
            models.append(model)
        
        return ModelListResponse(object="list", data=models)
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Ollama service unavailable: {str(e)}")


@router.post("/chat/completions")
async def chat_completion(
    request: ChatCompletionRequest,
    background_tasks: BackgroundTasks,
) -> StreamingResponse:
    """
    Chat completion endpoint compatible with OpenAI's API.
    Streams responses from Ollama.
    """
    model = request.model or settings.DEFAULT_MODEL
    
    # Convert messages to Ollama format
    messages = [{"role": msg.role.value, "content": msg.content} for msg in request.messages]

    if model == "IsIran AI":
        return StreamingResponse(stream_response(model, messages, request), media_type="text/event-stream")
    else:
        return StreamingResponse(rag.stream_query(messages), media_type="text/event-stream")


@router.post("/completions")
async def completion(request: ChatCompletionRequest) -> CompletionResponse:
    """
    Completions endpoint compatible with OpenAI's API.
    """
    model = request.model or settings.DEFAULT_MODEL
    
    # Convert messages to a single prompt string
    prompt = "\n".join([f"{msg.role.value}: {msg.content}" for msg in request.messages])
    
    try:
        llm = ChatOllama(model="gemma3:4b",
                         base_url=os.getenv("OLLAMA_BASE_URL", "http://192.168.9.114:11434"),
                         temperature=request.temperature,
                         top_p=request.top_p,
                         stop=request.stop)

        data = llm.invoke(input=prompt)
        # Format as OpenAI completion response
        completion_response = CompletionResponse(
            id=f"cmpl-{uuid.uuid4()}",
            object="text_completion",
            created=int(time.time()),
            model=model,
            choices=[
                CompletionChoice(
                    text=data.get("response", ""),
                    index=0,
                    finish_reason="stop",
                )
            ],
        )
        
        return completion_response
    
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Ollama service unavailable: {str(e)}")
