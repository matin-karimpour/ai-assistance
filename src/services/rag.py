"""
Simple RAG (Retrieval-Augmented Generation) service.

Combines:
1. PDF ingestion and text chunking (via pdf_reader)
2. Vector storage (via vec_db_handler / Milvus)
3. LLM generation (via ollama_service)
"""
import os
import time
import json
from typing import List, Optional, Dict, Any, Generator
from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_milvus import Milvus
from langchain_ollama import OllamaEmbeddings, ChatOllama
from models.rag_service import (
    RAGQueryResponse,
    IngestionResponse,
    RetrievalResponse,
    SourceDocument,
)


class RAG:

    def __init__(
        self,
        llm_model: str = "gemma3:4b",
        embedding_model: str = "embeddinggemma",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 3,
    ):
    
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        embeddings = OllamaEmbeddings(model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
                                      base_url=os.getenv("OLLAMA_BASE_URL"))
        self.vector_db = Milvus(
            embedding_function=embeddings,
            connection_args={
                # This will now resolve to http://standalone:19530
                "uri": "http://localhost:19530"
            },
            collection_name="docs_collection",
        )
        self.retrievedb = self.vector_db.as_retriever()
        # Initialize LLM service
        self.llm_service = ChatOllama(
            model=os.getenv("OLLAMA_LLM_MODEL"),
            temperature=0.7,
            base_url=os.getenv("OLLAMA_BASE_URL"),
        )

    def ingest_pdf(self, pdf_path: str, metadata: Optional[Dict[str, Any]] = None) -> IngestionResponse:
        """Load a PDF and store its chunks in the vector database.
        
        Args:
            pdf_path: Path to PDF file
            metadata: Optional metadata to attach to documents
            
        Returns:
            IngestionResponse with ingestion details
        """
        # Read PDF text
        loader = PyMuPDFLoader(pdf_path)
        doc = loader.load()
        self.vector_db.add_documents(documents=doc, metadata=metadata or {})
        
        return IngestionResponse(
            chunks_ingested=len(doc),
            source=pdf_path,
            total_documents=len(doc)
        )

    def ingest_text(self, text: str, source: str, metadata: Optional[Dict[str, Any]] = None) -> IngestionResponse:
        """Ingest plain text and store chunks in vector database.
        
        Args:
            text: Raw text to ingest
            source: Source identifier (e.g., filename or URL)
            metadata: Optional additional metadata
            
        Returns:
            IngestionResponse with ingestion details
        """
        # Chunk the text
        self.vector_db.add_texts(
            texts=[text],
            metadatas=[{**(metadata or {}), "source": source}],
        )
        
        return IngestionResponse(
            chunks_ingested=1,
            source=source,
            total_documents=1
        )

    def retrieve(self, query: str) -> List[Document]:
        """Retrieve relevant documents for a query (returns raw LangChain Documents).
        
        Args:
            query: User query
            
        Returns:
            List of relevant documents
        """
        return self.retrievedb.invoke(query)

    def retrieve_documents(self, query: str) -> RetrievalResponse:
        """Retrieve relevant documents for a query (returns Pydantic model).
        
        Args:
            query: User query
            
        Returns:
            RetrievalResponse with retrieved documents
        """
        docs = self.retrieve(query)
        print("Retrieved docs:", docs)
        source_docs = [
            SourceDocument(
                content=doc.page_content,
                metadata=doc.metadata,
            )
            for doc in docs
        ]
        
        return RetrievalResponse(
            query=query,
            documents=source_docs,
            num_documents=len(source_docs)
        )

    @staticmethod
    def format_chat_history( messages: list) -> str:
        """Convert list of message dicts to a string format for the prompt."""
        formatted_history = []
        # We skip the very last message because that is the current 'user' question
        # which is handled separately.
        for msg in messages[:-1]:
            role = msg.get("role")
            content = msg.get("content")
            if role == "user":
                formatted_history.append(f"Human: {content}")
            elif role == "assistant":
                formatted_history.append(f"Assistant: {content}")
        return "\n".join(formatted_history)

    def get_standalone_question(self, chat_history: str, question: str) -> str:
        """
        Uses the LLM to rewrite the user question based on history.
        Example: "How do I fix it?" -> "How do I fix the pH sensor error?"
        """
        if not chat_history.strip():
            return question

        CONDENSE_QUESTION_PROMPT = self.get_condense_question_prompt()
        prompt = CONDENSE_QUESTION_PROMPT.format(chat_history=chat_history, question=question)
        # We use the same LLM, or you could use a smaller/faster model for this step
        standalone = self.llm_service.invoke(prompt).content.strip()
        print(f"Original: {question} | Standalone: {standalone}")
        return standalone


    def query(self, messages: str, include_sources: bool = True, hr_source: bool = False) -> RAGQueryResponse:
        """Run a complete RAG query: retrieve context and generate answer.
        
        Args:
            messages: User query
            include_sources: Whether to include source documents in response
            
        Returns:
            RAGQueryResponse with answer, sources, and metadata
        """



        # 1. Format History
        chat_history_str = ""


        standalone_query = messages
        sources = None
        if hr_source:
            prompt = self.format_system_prompt_hr(query=standalone_query)
            answer = self.llm_service.invoke(prompt)
            return RAGQueryResponse(
                query=standalone_query,
                answer=answer.content,
                num_sources=0,
                sources=sources
            )
        if include_sources:
            # Retrieve relevant documents
            retrieved_docs = self.retrieve(standalone_query)

            # Build context
            context = "\n\n".join([
                f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
                for doc in retrieved_docs
            ])

            # Build prompt
            prompt = self.format_system_prompt(query=standalone_query, context=context, chat_history=chat_history_str)

            # Generate answer using LLM
            answer = self.llm_service.invoke(prompt)

            # Build sources list


            sources = [
                SourceDocument(
                    content=doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    metadata=doc.metadata,
                )
                for doc in retrieved_docs
            ]
            print(sources)
            return RAGQueryResponse(
                query=standalone_query,
                answer=answer.content,
                num_sources=len(retrieved_docs),
                sources=sources
            )
        else:
            prompt = self.format_system_prompt_without_rag(query=standalone_query, chat_history=chat_history_str)
            answer = self.llm_service.invoke(prompt)
            return RAGQueryResponse(
                query=standalone_query,
                answer=answer.content,
                num_sources=0,
                sources=sources
            )

    def stream_query(self, messages: List[Dict], openai_format:bool=True) -> Generator[str, None, None]:
        """Stream a RAG answer token by token (for long responses). 
        
        Args:
            messages: User query
            
        Yields:
            Response tokens
        """
        user_message = next((m for m in reversed(messages) if m.get("role") == "user"), None)

        original_query = user_message["content"]

        # 1. Format History
        chat_history_str = self.format_chat_history(messages)

        # 2. Generate Standalone Question (for Retrieval & Routing)
        # If there is history, we rewrite the query. If not, we use the original.
        if chat_history_str:
            standalone_query = self.get_standalone_question(chat_history_str, original_query)
        else:
            standalone_query = original_query
        # Retrieve relevant documents
        retrieved_docs = self.retrieve(standalone_query)
        print("Retrieved docs:", retrieved_docs)
        
        # Build context
        context = "\n\n".join([
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in retrieved_docs
        ])
        
        # Build prompt
        prompt = self.format_system_prompt(query=standalone_query, context=context, chat_history=chat_history_str)

        # Stream response

        for chunk_data in self.llm_service.stream(prompt):
            if openai_format:
                yield self.convert_to_openai(chunk_data)
            else:
                yield chunk_data.content

    @staticmethod
    def convert_to_openai(chunk_data: AIMessageChunk):
        finish_reason = None
        content = chunk_data.content
        done = chunk_data.response_metadata.get("done", False)

        if done:
            finish_reason = "stop"

        # Format as OpenAI streaming response
        openai_chunk = {
            "id": chunk_data.id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "IsIran AI RAG",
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
            return f"data: {json.dumps(openai_chunk)}\n\n"

        # Send final [DONE] message

        return "data: [DONE]\n\n"


    @staticmethod
    def format_system_prompt(query: str, context: str, chat_history: str) -> str:
        system_prompt = f"""You are a helpful assistant. Answer the following question based on the provided context. 
    If the context does not contain the answer, respond with "I don't know".

    Context:
    {context}
    
    CHAT HISTORY:
    {chat_history}
    Question: {query}

    Answer:"""

        return system_prompt

    @staticmethod
    def format_system_prompt_without_rag(query: str, chat_history: str) -> str:
        """
        Formats a prompt for a standard chat interaction where no external
        documents (RAG) are being injected.
        """
        system_prompt = f"""You are a helpful, witty, and grounded AI assistant. 
        Use the chat history provided below to maintain continuity and tone. 
        If a question is completely unrelated to previous context and you lack 
        the information to answer, be honest about your limitations.
        Always answer in Persian language.

        ---
        CHAT HISTORY:
        {chat_history}
        ---

        Current User Question: {query}

        Assistant Response:"""

        return system_prompt

    @staticmethod
    def get_condense_question_prompt() -> str:
        condensed_question = """
        You are a query rewriting assistant. Your ONLY job is to rephrase the "Follow Up Input" into a standalone question that can be understood without the Chat History.
        
        Rules:
        1. Replace pronouns (it, he, she, they, that) with the specific nouns they refer to from the Chat History.
        2. Do NOT answer the question.
        3. Do NOT add new information or context that wasn't in the history.
        4. If the input is already a standalone question, return it exactly as is.
        5. Keep the output concise (one sentence).
        
        Chat History:
        {chat_history}
        
        Follow Up Input: {question}
        
        Standalone Question:
        """
        return condensed_question

    @staticmethod
    def format_system_prompt_hr(query: str) -> str:

        system_prompt = f"""You are a highly skilled SQL generation assistant that transforms user‑written natural language queries into **precise, safe, and efficient SQL** statements.  
Your work is focused on the **PERSONS** table whose schema is shown below.  
All interactions are in Persian, and the model must understand and respect the semantics of the column names (e.g., gender values like «مرد»/«زن», marital statuses, etc.).

Table: PERSONS
| Column Name        | Data Type | Description |
|--------------------|-----------|-------------|
| PERSON_ID          | NUMBER    | Unique identifier for each person. |
| FIRST_NAME         | VARCHAR   | First name of the person. |
| LAST_NAME          | VARCHAR   | Last name of the person. |
| FATHER_NAME        | VARCHAR   | Name of the person's father. |
| NATIONAL_ID        | VARCHAR   | National ID number of the person. |
| GENDER             | VARCHAR   | Gender of the person (e.g., «مرد» for male, «زن» for female). |
| BIRTHDAY           | DATE      | Date of birth of the person. |
| MARITAL_STATUS     | VARCHAR   | Marital status of the person (e.g., «مجرد», «متاهل», «همسر فوت شده», «مطلقه»). |
| MILITARY_STATUS    | VARCHAR   | Military service status (e.g., «پایان خدمت», «معاف», «در حال خدمت», «مشمول»). |
| DEGREE             | VARCHAR   | Educational degree of the person (e.g., «لیسانس», «دیپلم», «دکتری», «کارشناسی ارشد»). |
| JOB_TITLE          | VARCHAR   | Job title of the person. |
| COMPANY_NAME       | VARCHAR   | Name of the company the person works for. |
| DATE_OF_HIRE       | DATE      | Date the person was hired. |
| CONTRACT_END_DATE  | DATE      | Date the employment contract ends. |
| SALARY             | NUMBER    | Salary of the person. |
| LOAN_AMOUNT        | NUMBER    | Amount of loan taken by the person. |
| PHONE              | NUMBER   | Phone number of the person. |
| CITY               | VARCHAR   | City of residence. |
| ADDRESS            | VARCHAR   | Address of the person. |
| MANAGER_ID         | NUMBER    | ID of the person's manager (references PERSON_ID within the same table). |

### Task

1. **Read** the user’s natural‑language request (in Persian).  
2. **Translate** it into a **single, correct SQL** query that can run against the PERSONS table.  
3. **Ensure** the query uses the exact column names from the schema and respects any Persian terms (e.g., «مرد», «زن»).  
4. **Guard** against unsafe operations: the query should not contain `DROP`, `DELETE` (unless explicitly requested), or other destructive commands unless the user’s request clearly demands them.
5. **Beutufy** the output in Markdown format

### Example


    "question": "لطفاً تعداد تاریخ‌های استخدام افرادی را که مبلغ وام آن‌ها کمتر یا مساوی با صفر است و کد ملی آن‌ها '6374178224' است بازیابی کنید.",
    "query": "SELECT COUNT(DATE_OF_HIRE) FROM PERSONS WHERE LOAN_AMOUNT <= 0 AND NATIONAL_ID = '6374178224'"
,

    "question": "لطفاً کمترین جنسیت افرادی را که مبلغ وام آن‌ها پنجاه میلیون است و تعداد ردیف‌ها کمتر از پنجاه و هشت است گروه‌بندی کرده و بازیابی کنید.",
    "query": "SELECT MIN(GENDER) FROM PERSONS WHERE LOAN_AMOUNT = 50000000 AND ROWNUM < 58 GROUP BY GENDER"
,

    "question": "لطفاً وضعیت نظام وظیفه و شماره تلفن افرادی را که جنسیت آن‌ها 'زن' است، شناسه مدیر آن‌ها کمتر از هزار و ششصد و پنجاه است، و تعداد ردیف‌ها کمتر از صد و پنجاه و پنج است به ترتیب نزولی بر اساس شماره تلفن بازیابی کنید.",
    "query": "SELECT MILITARY_STATUS , PHONE FROM PERSONS WHERE GENDER = 'زن' AND MANAGER_ID < 1650 AND ROWNUM < 155 ORDER BY PHONE DESC"
,

    "question": "لطفاً تعداد افرادی را که مدرک آن‌ها 'لیسانس' است و عنوان شغلی آن‌ها 'راننده' است گروه‌بندی کرده و بازیابی کنید.",
    "query": "SELECT COUNT(DEGREE) FROM PERSONS WHERE DEGREE = 'لیسانس' AND JOB_TITLE = 'راننده' GROUP BY DEGREE"
,

    "question": "لطفاً سال پایان قرارداد و بیشترین حقوق افراد را بر اساس سال پایان قرارداد گروه‌بندی کرده و فقط برای سال‌هایی که بیشترین حقوق حداقل دو هزار و بیست و یک تا باشد بازیابی کنید.",
    "query": "SELECT EXTRACT(YEAR FROM CONTRACT_END_DATE) as year, MAX(salary) FROM PERSONS GROUP BY EXTRACT(YEAR FROM CONTRACT_END_DATE) HAVING MAX(salary) >= 2021"
,

    "question": "لطفاً تعداد شناسه شخصیت‌ها را که نام پدر آن‌ها 'اميرمحمد' است، تاریخ استخدام آن‌ها برابر با '1359-12-12' است، کد ملی آن‌ها '6349985981' است، و تعداد ردیف‌ها کمتر از نوزده است گروه‌بندی کرده و بازیابی کنید.",
    "query": "SELECT COUNT(PERSON_ID) FROM PERSONS WHERE FATHER_NAME = 'اميرمحمد' AND DATE_OF_HIRE = TO_DATE('1359-12-12' , 'YYYY-MM-DD') AND NATIONAL_ID = '6349985981' AND ROWNUM < 19 GROUP BY PERSON_ID"
,

---  
**Remember:** the goal is to generate clear, executable SQL that aligns perfectly with the schema and the user’s intent.

Current User Question: {query}"""
        return system_prompt
# Convenience functions for quick usage
_rag_instance: Optional[RAG] = None


def init_rag(
    llm_model: str = "gemma3:4b",
    embedding_model: str = "embeddinggemma",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    top_k: int = 3,
) -> RAG:
    """Initialize and return a singleton RAG instance.
    
    Args:
        llm_model: Ollama LLM model
        embedding_model: Ollama embedding model
        chunk_size: Text chunk size
        chunk_overlap: Overlap between chunks
        top_k: Number of documents to retrieve
        
    Returns:
        RAG instance
    """
    global _rag_instance
    _rag_instance = RAG(
        llm_model=llm_model,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
    )
    return _rag_instance


def get_rag() -> RAG:
    """Get the current RAG instance. Must call init_rag() first."""
    if _rag_instance is None:
        raise RuntimeError("RAG not initialized. Call init_rag() first.")
    return _rag_instance

