import os
import time
import json
import uuid
import httpx
from typing import Generator
from langchain_ollama import ChatOllama

def stream_response(model, messages, request) -> Generator[str, None, None]:
    """Stream response from Ollama in OpenAI format"""
    try:
        finish_reason = None
        print( 3 *"\n" ,"model:", model)  # Debugging output
        print( 3 *"\n" ,"messages:", messages)  # Debugging output
        llm = ChatOllama(model="gpt-oss:20b",
                         base_url="http://192.168.50.49:11434",
                         temperature=request.temperature,
                         top_p=request.top_p,
                         stop=request.stop)
        for chunk_data in llm.stream(input=messages):


            content = chunk_data.content
            done = chunk_data.response_metadata.get("done", False)

            if done:
                finish_reason = "stop"

            # Format as OpenAI streaming response
            openai_chunk = {
                "id": chunk_data.id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": content if content else None,
                            "role": "assistant" if content else None,
                        },
                        "finish_reason": finish_reason if done else None,
                    }
                ],
            }
            if content or done:
                yield f"data: {json.dumps(openai_chunk)}\n\n"

        # Send final [DONE] message
        yield "data: [DONE]\n\n"
    except httpx.RequestError as e:
        error_chunk = {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "error": str(e),
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"