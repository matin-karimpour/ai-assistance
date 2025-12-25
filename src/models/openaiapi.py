from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import enum


class MessageRole(str, enum.Enum):
    system = "system"
    user   = "user"
    assistant = "assistant"


class ChatMessage(BaseModel):
    role: MessageRole
    content: str


class ChatCompletionRequest(BaseModel):
    """
    The payload for the /v1/chat/completions endpoint.
    """
    model: str = Field(..., description="OpenAI model name, e.g. gpt‑3.5‑turbo")
    messages: List[ChatMessage] = Field(..., description="Conversation history")
    temperature: Optional[float] = Field(
        None, ge=0, le=2, description="Sampling temperature (0‑2)"
    )
    top_p: Optional[float] = Field(
        None, ge=0, le=1, description="Nucleus sampling probability (0‑1)"
    )
    max_tokens: Optional[int] = Field(
        None, ge=1, description="Maximum tokens to generate"
    )
    n: Optional[int] = Field(
        None, ge=1, description="Number of completions to generate"
    )
    stop: Optional[Any] = Field(
        None, description="Stop sequence(s) – string or list of strings"
    )
    presence_penalty: Optional[float] = Field(
        None, ge=-2, le=2, description="Presence penalty (-2 to 2)"
    )
    frequency_penalty: Optional[float] = Field(
        None, ge=-2, le=2, description="Frequency penalty (-2 to 2)"
    )
    logit_bias: Optional[Dict[str, int]] = Field(
        None,
        description="Logit bias adjustments – keys are token IDs, values -100…100",
    )
    user: Optional[str] = Field(
        None, description="Optional user identifier for per‑user rate‑limits"
    )



class CompletionChoice(BaseModel):
    text: str
    index: int
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str]



class CompletionResponse(BaseModel):
    """
    The response from /v1/completions
    """
    id: str
    object: str
    created: int
    model: str
    choices: List[CompletionChoice]


class ModelPermission(BaseModel):
    """
    Model permission information
    """
    id: str = Field(default="", description="Permission ID")
    object: str = Field(default="model_permission", description="Object type")
    created: int = Field(description="Creation timestamp")
    allow_create_engine: bool = Field(default=False)
    allow_sampling: bool = Field(default=True)
    allow_logprobs: bool = Field(default=True)
    allow_search_indices: bool = Field(default=False)
    allow_view: bool = Field(default=True)
    allow_fine_tuning: bool = Field(default=False)
    organization: str = Field(default="*", description="Organization")
    group_id: Optional[str] = Field(default=None)
    is_blocking: bool = Field(default=False)


class Model(BaseModel):
    """
    Model information compatible with OpenAI API
    """
    id: str = Field(..., description="Model identifier")
    object: str = Field(default="model", description="Object type")
    created: int = Field(..., description="Creation timestamp")
    owned_by: str = Field(default="ollama", description="Owner of the model")
    permission: List[ModelPermission] = Field(default_factory=list, description="Model permissions")
    root: Optional[str] = Field(default=None, description="Root model ID")
    parent: Optional[str] = Field(default=None, description="Parent model ID")


class ModelListResponse(BaseModel):
    """
    Response for /v1/models endpoint
    """
    object: str = Field(default="list", description="Response object type")
    data: List[Model] = Field(..., description="List of models")
