"""Routes for managing documents ingested into Milvus.

Provides CRUD endpoints for the `ManageDocs` service.
"""
import os
import json
import tempfile
from typing import Optional, Dict, Any

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel

from services.manage_docs import init_manage_docs, get_manage_docs


router = APIRouter(prefix="/manage_docs", tags=["ManageDocs"])

# Ensure service is initialized
manage_docs = init_manage_docs()


class IngestResponse(BaseModel):
    chunks_ingested: int
    source: str
    total_documents: int


@router.get("/", summary="List all managed documents")
async def list_documents():
    # Prefer Milvus-backed listing; fall back to the local index
    try:
        milvus_list = manage_docs.list_documents_milvus()
        if milvus_list:
            return milvus_list
    except Exception:
        pass

    idx = manage_docs.list_documents()
    # return as list of {doc_id, ...}
    return [{"doc_id": k, **v} for k, v in idx.items()]


@router.get("/{doc_id}", summary="Get a document entry by id")
async def get_document(doc_id: str):
    # Try Milvus first
    try:
        milvus_entry = manage_docs.get_document_milvus(doc_id)
        if milvus_entry:
            return {"doc_id": doc_id, **milvus_entry}
    except Exception:
        pass

    entry = manage_docs.get_document(doc_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": doc_id, **entry}


@router.post("/add", summary="Add a document (file upload or text)")
async def add_document(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    source: Optional[str] = Form(None),
    metadata: Optional[str] = Form(None),
):
    """Upload a file (pdf/docx/txt) or submit text to ingest.

    - If `file` is provided, it will be saved temporarily and ingested.
    - If `text` is provided, it will be ingested as a single document; `source` is required in that case.
    - `metadata` may be a JSON string.
    """
    meta = None
    if metadata:
        try:
            meta = json.loads(metadata)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid metadata JSON")

    if file is not None:
        # Save to temp file and ingest
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        resp = manage_docs.ingest_file(tmp_path, metadata=meta)
        # clean up temp file
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        return resp.dict()

    if text is not None:
        if not source:
            raise HTTPException(status_code=400, detail="`source` is required when ingesting text")
        resp = manage_docs.ingest_text(text=text, source=source, metadata=meta)
        return resp.dict()

    raise HTTPException(status_code=400, detail="No input provided. Upload a file or provide `text`.")


class UpdateMetadataRequest(BaseModel):
    metadata: Dict[str, Any]


@router.put("/{doc_id}", summary="Update metadata for a managed document")
async def update_document(doc_id: str, req: UpdateMetadataRequest):
    ok = manage_docs.update_metadata(doc_id, req.metadata)
    if not ok:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": doc_id, "updated": True}


@router.delete("/{doc_id}", summary="Delete a managed document")
async def delete_document(doc_id: str):
    ok = manage_docs.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": doc_id, "deleted": True}
