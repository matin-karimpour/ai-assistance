"""Manage documents and ingest into Milvus using LangChain loaders.

Provides simple APIs to ingest plain text, PDF and Word (.docx) files
into a Milvus collection using an Ollama embedding model by default.

Usage:
    mgr = ManageDocs(collection_name="my_collection")
    mgr.ingest_pdf("/path/to/file.pdf", metadata={"source": "file.pdf"})
    mgr.ingest_docx("/path/to/file.docx")
    mgr.ingest_text("some text...", source="inline_text")
"""
import os
from typing import Optional, Dict, Any, List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader

from langchain_milvus import Milvus
import json
import uuid
from pymilvus import connections, Collection  # type: ignore
from langchain_ollama import OllamaEmbeddings

from models.rag_service import IngestionResponse


class ManageDocs:
    """Service to ingest documents into Milvus using LangChain.

    The class uses `OllamaEmbeddings` by default; you may pass a custom
    embedding function if required.
    """

    def __init__(
        self,
        collection_name: str = "rag_collection",
        connection_args: Optional[Dict[str, str]] = None,
        embedding_function: Optional[object] = None,
    ):
        self.collection_name = collection_name
        self.connection_args = connection_args or {"host": "localhost", "port": "19530"}

        if embedding_function is None:
            embeddings = OllamaEmbeddings(
                model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
                base_url=os.getenv("OLLAMA_BASE_URL"),
            )
            self.embedding_function = embeddings
        else:
            self.embedding_function = embedding_function

        self.vector_db = Milvus(
            embedding_function=self.embedding_function,
            connection_args=self.connection_args,
            collection_name=self.collection_name,
        )
        print(self.vector_db.collection_name)

        self.retriverdb = self.vector_db.as_retriever()
        
        # index file to track documents (doc_id => metadata)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self._index_path = os.path.join(root, "manage_docs_index.json")
        if not os.path.exists(self._index_path):
            with open(self._index_path, "w", encoding="utf-8") as fh:
                json.dump({}, fh)

    def ingest_text(self, text: str, source: str, metadata: Optional[Dict[str, Any]] = None) -> IngestionResponse:
        """Ingest a plain text string into Milvus.

        Args:
            text: The raw text to ingest.
            source: Identifier for the source (filename, URL, etc.).
            metadata: Optional metadata dict to attach.

        Returns:
            IngestionResponse with counts.
        """
        doc_id = str(uuid.uuid4())
        meta = {**(metadata or {}), "source": source, "doc_id": doc_id}
        # Use add_texts helper (adds and chunks as appropriate)
        try:
            self.vector_db.add_texts(texts=[text], metadatas=[meta])
            chunks = 1
        except Exception:
            # Fallback: create a Document and add
            doc = Document(page_content=text, metadata=meta)
            self.vector_db.add_documents(documents=[doc], metadata=meta,)
            chunks = 1

        # persist to local index
        self._save_index_entry(doc_id, {"source": source, "metadata": meta, "chunks": chunks})

        return IngestionResponse(chunks_ingested=chunks, source=source, total_documents=chunks)

    def ingest_pdf(self, pdf_path: str, metadata: Optional[Dict[str, Any]] = None) -> IngestionResponse:
        """Load a PDF file and add its pages/chunks to Milvus.

        Args:
            pdf_path: Path to the PDF file.
            metadata: Optional metadata to attach to all resulting docs.

        Returns:
            IngestionResponse
        """
        doc_id = str(uuid.uuid4())
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        # Attach metadata to each document if provided
        for d in docs:
            d.metadata = {**(metadata or {}), "doc_id": doc_id, "source": pdf_path}
        
        print(metadata)
        self.vector_db.add_documents(documents=docs, metadata=metadata or {})

        self._save_index_entry(doc_id, {"source": pdf_path, "metadata": metadata or {}, "chunks": len(docs)})

        return IngestionResponse(chunks_ingested=len(docs), source=pdf_path, total_documents=len(docs))

    def ingest_docx(self, docx_path: str, metadata: Optional[Dict[str, Any]] = None) -> IngestionResponse:
        """Load a .docx file and add its content to Milvus.

        Tries a LangChain loader first; falls back to python-docx extraction if
        the loader is not available.
        """
        doc_id = str(uuid.uuid4())
        docs: List[Document] = []

        
        loader = Docx2txtLoader(docx_path)
        docs = loader.load()
       
        print("docs:   ",docs)
        for d in docs:
            print("d.metadata:   ",d.metadata)
            d.metadata = { **(metadata or {}), "doc_id": doc_id, "source": docx_path}

        self.vector_db.add_documents(documents=docs, metadata={})

        self._save_index_entry(doc_id, {"source": docx_path, "metadata": metadata or {}, "chunks": len(docs)})

        return IngestionResponse(chunks_ingested=len(docs), source=docx_path, total_documents=len(docs))

    # --- Index helpers ---
    def _load_index(self) -> Dict[str, Any]:
        try:
            with open(self._index_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {}

    def _save_index(self, idx: Dict[str, Any]) -> None:
        with open(self._index_path, "w", encoding="utf-8") as fh:
            json.dump(idx, fh, ensure_ascii=False, indent=2)

    def _save_index_entry(self, doc_id: str, entry: Dict[str, Any]) -> None:
        idx = self._load_index()
        idx[doc_id] = entry
        self._save_index(idx)

    def list_documents(self) -> Dict[str, Any]:
        # Try fetching documents from Milvus first; fall back to index file
        try:
            milvus_docs = self.list_documents_milvus()
            if milvus_docs:
                # return as dict keyed by doc_id when possible
                out: Dict[str, Any] = {}
                for item in milvus_docs:
                    # prefer a `doc_id` field in the returned record
                    key = item.get("doc_id") or item.get("docId") or str(item.get("id") or uuid.uuid4())
                    out[key] = item
                return out
        except Exception:
            # ignore errors and fall back to index file
            pass

        return self._load_index()

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        # Try Milvus first
        try:
            res = self.get_document_milvus(doc_id)
            if res:
                return res
        except Exception:
            pass

        return self._load_index().get(doc_id)

    # --- Milvus getters ---
    def list_documents_milvus(self) -> List[Dict[str, Any]]:
        """Query Milvus collection and return raw stored records (if any).

        Returns a list of dicts as returned by pymilvus Collection.query().
        If the collection is unreachable or empty, returns an empty list.
        """
        try:
            connections.connect(host=self.connection_args.get("host"), port=self.connection_args.get("port"))
            coll = Collection(self.collection_name)
            # request all stored fields; an empty expression should return all rows
            results = coll.query(expr=None, output_fields=["*"])
            return results or []
        except Exception:
            return []

    def get_document_milvus(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Query Milvus for a specific doc_id and return the first match as a dict.

        Falls back to None on any error or if not found.
        """
        try:
            connections.connect(host=self.connection_args.get("host"), port=self.connection_args.get("port"))
            coll = Collection(self.collection_name)
            expr = f'doc_id == "{doc_id}"'
            results = coll.query(expr=expr, output_fields=["*"])
            if not results:
                return None
            # return the first match
            return results[0]
        except Exception:
            return None

    def update_metadata(self, doc_id: str, metadata: Dict[str, Any]) -> bool:
        idx = self._load_index()
        if doc_id not in idx:
            return False
        idx[doc_id]["metadata"].update(metadata)
        self._save_index(idx)
        return True

    def delete_document(self, doc_id: str) -> bool:
        """Attempt to delete document vectors from Milvus and remove index entry.

        If deletion from Milvus fails, the index entry is still removed.
        """
        idx = self._load_index()
        if doc_id not in idx:
            return False
        # Try removing from Milvus by metadata field "doc_id"
        try:
            connections.connect(host=self.connection_args.get("host"), port=self.connection_args.get("port"))
            coll = Collection(self.collection_name)
            # Milvus expression to delete by doc_id field (string)
            expr = f'doc_id == "{doc_id}"'
            coll.delete(expr)
        except Exception:
            # best-effort; ignore errors
            pass

        # remove from index
        del idx[doc_id]
        self._save_index(idx)
        return True

    def ingest_file(self, path: str, metadata: Optional[Dict[str, Any]] = None) -> IngestionResponse:
        """Autodetect file type and ingest accordingly.

        Supports `.pdf`, `.docx`, `.txt`. For plain text files we ingest the
        file content as a single document.
        """
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            return self.ingest_pdf(path, metadata=metadata)
        if ext in (".docx", ".doc"):
            return self.ingest_docx(path, metadata=metadata)
        if ext in (".txt", ".md"):
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
            return self.ingest_text(text=text, source=path, metadata=metadata)

        raise ValueError(f"Unsupported file extension: {ext}")


_manage_docs_instance: Optional[ManageDocs] = None


def init_manage_docs(collection_name: str = "docs_collection", connection_args: Optional[Dict[str, str]] = None) -> ManageDocs:
    global _manage_docs_instance
    _manage_docs_instance = ManageDocs(collection_name=collection_name, connection_args=connection_args)
    return _manage_docs_instance


def get_manage_docs() -> ManageDocs:
    if _manage_docs_instance is None:
        raise RuntimeError("ManageDocs not initialized. Call init_manage_docs() first.")
    return _manage_docs_instance
