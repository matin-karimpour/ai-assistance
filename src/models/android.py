from typing import Dict, Optional, Any, List
from .rag_service import SourceDocument
from pydantic import BaseModel


class ChatCompletionRequest(BaseModel):
    question: str
    device_id: Optional[str] | None = None
    metadata: Optional[Dict[str, Any]] | None = None
    rag_only: Optional[bool] | None = None
    hr_source: Optional[bool] | None = None

class ChatCompletionResponse(BaseModel):
    answer: str
    sources: Optional[List[SourceDocument]] | None = None

