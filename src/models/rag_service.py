
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class SourceDocument(BaseModel):
    """Schema for a source document in RAG responses."""
    
    content: str = Field(..., description="Preview of document content (max 200 chars)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")


class RAGQueryResponse(BaseModel):
    """Schema for RAG query response."""
    
    query: str = Field(..., description="The user's query")
    answer: str = Field(..., description="Generated answer from the LLM")
    num_sources: int = Field(..., description="Number of source documents used")
    sources: Optional[List[SourceDocument]] = Field(
        default=None, 
        description="List of source documents if include_sources=True"
    )


class IngestionResponse(BaseModel):
    """Schema for document ingestion response."""
    
    chunks_ingested: int = Field(..., description="Number of chunks ingested")
    source: str = Field(..., description="Source identifier")
    total_documents: int = Field(default=0, description="Total documents in the collection")


class RetrievalResponse(BaseModel):
    """Schema for document retrieval response."""
    
    query: str = Field(..., description="The search query")
    documents: List[SourceDocument] = Field(..., description="Retrieved documents")
    num_documents: int = Field(..., description="Number of documents retrieved")
