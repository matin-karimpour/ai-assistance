"""
Android-compatible API routes combining models, chat completions, and text completions.
"""

from typing import Optional
from typing import Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks, UploadFile, File, Form, Depends
from models.android import ChatCompletionRequest, ChatCompletionResponse
from services.stt import init_stt
from services.rag import init_rag
from services.vision import get_vision_service


# Create router for OpenAI-compatible endpoints
router = APIRouter(prefix="/api", tags=["android Compatible"])
rag = init_rag()
stt = init_stt()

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


@router.post("/query/voice", response_model=ChatCompletionResponse)
async def chat_with_voice(
        file: UploadFile = File(...),
        device_id: Optional[str] = Form(None),
        rag_only: Optional[bool] = Form(False)
) -> ChatCompletionResponse:
    """
    Accepts an audio file, transcribes it using Vosk,
    and then queries the RAG system.
    """
    # 1. Read the audio file
    try:
        audio_content = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read audio file: {e}")

    # 2. Transcribe
    transcribed_text = stt.transcribe(audio_content)

    if not transcribed_text:
        return ChatCompletionResponse(
            answer="I'm sorry, I couldn't understand the audio. Please try again.",
            sources=[]
        )

    # 3. Query RAG using the transcribed text
    response = rag.query(transcribed_text, include_sources=rag_only)

    return ChatCompletionResponse(
        answer=response.answer,
        sources=response.sources
    )


@router.post("/query/vision")
async def process_image(
        file: UploadFile = File(...),
        question: str = Form("Analyze this image."),
        vision_service=Depends(get_vision_service)
):
    image_data = await file.read()

    # The service will automatically apply the System Prompt
    answer = await vision_service.analyze_image(image_data, question)

    return {"answer": answer}
