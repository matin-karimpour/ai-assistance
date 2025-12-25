"""
Android-compatible API routes combining models, chat completions, and text completions.
"""


from fastapi import APIRouter, HTTPException, BackgroundTasks
from models.android import ChatCompletionRequest, ChatCompletionResponse
from services.rag import init_rag
# Create router for OpenAI-compatible endpoints
router = APIRouter(prefix="/api", tags=["android Compatible"])
rag = init_rag()


@router.post("/query")
async def chat_completion(
        request: ChatCompletionRequest,
        background_tasks: BackgroundTasks,
) -> ChatCompletionResponse:
    """
    Chat completion endpoint compatible with OpenAI's API.
    Streams responses from Ollama.
    """
    # model = request.model or settings.DEFAULT_MODEL

    # Convert messages to Ollama format
    response = rag.query(request.question, include_sources=request.rag_only)

    return ChatCompletionResponse(answer=response.answer, sources=response.sources)


