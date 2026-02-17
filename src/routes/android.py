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
import json
from fastapi.responses import StreamingResponse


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
    print(request)
    # Convert messages to Ollama format
    response = rag.query(request.question,
                         include_sources=request.rag_only,
                         hr_source=request.hr_source)

    return ChatCompletionResponse(answer=response.answer, sources=response.sources, )


@router.post("/query/voice")
async def chat_with_voice(
    file: UploadFile = File(...),
    device_id: Optional[str] = Form(None),
    rag_only: Optional[bool] = Form(False),
    hr_source: Optional[bool] = Form(False),
):
    async def event_generator():
        # 1. Read the audio file
        try:
            audio_content = await file.read()
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            return

        # 2. Transcribe
        transcribed_text = stt.transcribe(audio_content)

        if not transcribed_text:
            yield f"data: {json.dumps({'answer': 'Could not understand audio.'})}\n\n"
            return

        # --- STEP 1: Send Transcription First ---
        yield f"data: {json.dumps({'status': 'transcribed', 'text': transcribed_text})}\n\n"

        # 3. Query RAG using the transcribed text
        response = rag.query(transcribed_text, include_sources=rag_only, hr_source=hr_source)

        # --- STEP 2: Send Final Answer ---
        final_payload = {
            "status": "completed",
            "answer": response.answer,
            "sources": response.sources
        }
        yield f"data: {json.dumps(final_payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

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
