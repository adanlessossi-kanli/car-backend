# api_v2.py
# Improved FastAPI application with production-ready features

import logging
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any
from datetime import datetime
import tempfile
import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

from config import settings
from middleware import APIKeyMiddleware, RateLimitMiddleware, RequestLoggingMiddleware
from ingestion import DocumentIngester, FileIngestionError, MAX_FILE_SIZE
from vector_store import VectorStore
from engine import context_engine
from helpers import helper_sanitize_input

# === Configuration ===
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# === Application State ===
class AppState:
    """Application state container."""
    def __init__(self):
        self.openai_client = None
        self.pinecone_client = None
        self.pinecone_index = None
        self.vector_store = None
        self.ingester = DocumentIngester(max_file_size=settings.max_file_size)
        self.initialized = False

app_state = AppState()

# === Lifespan Management ===
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    # Startup
    logging.info("🚀 Starting Context Engine API...")
    
    # Auto-initialize if index name is provided
    if settings.pinecone_index_name:
        try:
            from utils import initialize_clients
            openai_client, pinecone_client = initialize_clients()
            
            if openai_client and pinecone_client:
                app_state.openai_client = openai_client
                app_state.pinecone_client = pinecone_client
                app_state.pinecone_index = pinecone_client.Index(settings.pinecone_index_name)
                app_state.vector_store = VectorStore(
                    client=openai_client,
                    index=app_state.pinecone_index,
                    embedding_model=settings.embedding_model
                )
                app_state.initialized = True
                logging.info("✅ Auto-initialized with environment configuration")
        except Exception as e:
            logging.warning(f"Auto-initialization failed: {e}. Use /initialize endpoint.")
    
    yield
    
    # Shutdown
    logging.info("🛑 Shutting down Context Engine API...")

# === FastAPI App ===
app = FastAPI(
    title="Context Engine API v2",
    description="Production-ready API for document ingestion and AI-powered chat execution",
    version="2.0.0",
    lifespan=lifespan
)

# === Middleware ===
# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging
app.add_middleware(RequestLoggingMiddleware)

# Rate limiting
if settings.rate_limit_per_minute > 0:
    app.add_middleware(RateLimitMiddleware, requests_per_minute=settings.rate_limit_per_minute)

# API key authentication
if settings.api_keys_list:
    app.add_middleware(
        APIKeyMiddleware,
        api_keys=settings.api_keys_list,
        api_key_header=settings.api_key_header
    )

# === Dependencies ===
async def get_app_state():
    """Dependency to ensure service is initialized."""
    if not app_state.initialized:
        raise HTTPException(
            status_code=503,
            detail="Service not initialized. Call /initialize or set PINECONE_INDEX_NAME in environment."
        )
    return app_state

# === Request/Response Models ===
class InitializeRequest(BaseModel):
    index_name: str = Field(..., description="Pinecone index name")
    generation_model: Optional[str] = Field(None, description="OpenAI generation model")
    embedding_model: Optional[str] = Field(None, description="OpenAI embedding model")

class ChatRequest(BaseModel):
    goal: str = Field(..., description="The high-level goal for the context engine", min_length=1)
    
    @validator('goal')
    def validate_goal(cls, v):
        if len(v.strip()) == 0:
            raise ValueError("Goal cannot be empty")
        # Sanitize input
        try:
            return helper_sanitize_input(v.strip())
        except ValueError as e:
            raise ValueError(f"Input validation failed: {e}")

class IngestPathRequest(BaseModel):
    file_paths: List[str] = Field(..., description="List of file paths to ingest", min_items=1)
    store_in_vector_db: bool = Field(True, description="Store in vector database")
    namespace: str = Field("knowledge", description="Pinecone namespace")

class IngestDirectoryRequest(BaseModel):
    directory_path: str = Field(..., description="Directory path to ingest")
    recursive: bool = Field(False, description="Search subdirectories")
    store_in_vector_db: bool = Field(True, description="Store in vector database")
    namespace: str = Field("knowledge", description="Pinecone namespace")

class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query", min_length=1)
    namespace: str = Field("knowledge", description="Pinecone namespace")
    top_k: int = Field(5, description="Number of results", ge=1, le=20)

class ChatResponse(BaseModel):
    status: str
    final_output: Optional[Any] = None
    trace: Optional[Dict] = None
    execution_time: Optional[float] = None
    error: Optional[str] = None

class IngestionResponse(BaseModel):
    status: str
    files_processed: int
    files_failed: int
    results: List[Dict[str, Any]]
    vector_storage: Optional[Dict] = None
    errors: Optional[List[Dict[str, str]]] = None

class SearchResponse(BaseModel):
    status: str
    results: List[Dict[str, Any]]
    query: str
    total_results: int

class HealthResponse(BaseModel):
    status: str
    initialized: bool
    timestamp: str
    version: str

class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[Dict] = None

# === Health Check ===
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health and initialization status."""
    return HealthResponse(
        status="healthy",
        initialized=app_state.initialized,
        timestamp=datetime.utcnow().isoformat(),
        version="2.0.0"
    )

# === Initialize Endpoint ===
@app.post("/initialize", tags=["System"])
async def initialize(request: InitializeRequest):
    """Initialize or reinitialize OpenAI and Pinecone clients."""
    try:
        from utils import initialize_clients
        
        logging.info("Initializing API clients...")
        openai_client, pinecone_client = initialize_clients()
        
        if not openai_client or not pinecone_client:
            raise HTTPException(status_code=500, detail="Failed to initialize API clients")
        
        # Update state
        app_state.openai_client = openai_client
        app_state.pinecone_client = pinecone_client
        app_state.pinecone_index = pinecone_client.Index(request.index_name)
        
        # Initialize vector store
        app_state.vector_store = VectorStore(
            client=openai_client,
            index=app_state.pinecone_index,
            embedding_model=request.embedding_model or settings.embedding_model
        )
        
        app_state.initialized = True
        
        logging.info("✅ API clients initialized successfully")
        
        return {
            "status": "initialized",
            "index_name": request.index_name,
            "generation_model": request.generation_model or settings.generation_model,
            "embedding_model": request.embedding_model or settings.embedding_model
        }
    except Exception as e:
        logging.error(f"Initialization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Initialization failed: {str(e)}")

# === Document Ingestion Endpoints ===
@app.post("/ingest/upload", response_model=IngestionResponse, tags=["Ingestion"])
async def upload_documents(
    files: List[UploadFile] = File(..., description="Documents to upload (PDF, DOCX, PPTX)"),
    store_in_vector_db: bool = True,
    namespace: str = "knowledge",
    state: AppState = Depends(get_app_state)
):
    """
    Upload, process, and optionally store documents in vector database.
    Supports PDF, DOCX, and PPTX files up to configured size limit.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    temp_dir = None
    try:
        # Create temporary directory
        temp_dir = tempfile.mkdtemp()
        temp_files = []
        
        # Save uploaded files
        for upload_file in files:
            file_path = Path(temp_dir) / upload_file.filename
            
            if file_path.suffix.lower() not in {'.pdf', '.docx', '.pptx'}:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {upload_file.filename}"
                )
            
            with open(file_path, 'wb') as f:
                content = await upload_file.read()
                
                if len(content) > settings.max_file_size:
                    raise HTTPException(
                        status_code=400,
                        detail=f"File too large: {upload_file.filename} exceeds {settings.max_file_size / (1024*1024):.1f}MB"
                    )
                
                f.write(content)
            
            temp_files.append(str(file_path))
        
        # Process files
        logging.info(f"Processing {len(temp_files)} uploaded files...")
        results = state.ingester.ingest_multiple_files(temp_files)
        
        # Store in vector database if requested
        vector_storage_result = None
        if store_in_vector_db and state.vector_store:
            logging.info(f"Storing {len(results)} documents in vector database...")
            vector_storage_result = state.vector_store.store_documents_batch(
                results,
                namespace=namespace,
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap
            )
        
        return IngestionResponse(
            status="completed",
            files_processed=len(results),
            files_failed=len(temp_files) - len(results),
            results=results,
            vector_storage=vector_storage_result
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Upload processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        if temp_dir and Path(temp_dir).exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

@app.post("/ingest/path", response_model=IngestionResponse, tags=["Ingestion"])
async def ingest_from_path(
    request: IngestPathRequest,
    state: AppState = Depends(get_app_state)
):
    """Ingest documents from server file paths."""
    try:
        results = state.ingester.ingest_multiple_files(request.file_paths)
        
        vector_storage_result = None
        if request.store_in_vector_db and state.vector_store:
            vector_storage_result = state.vector_store.store_documents_batch(
                results,
                namespace=request.namespace,
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap
            )
        
        return IngestionResponse(
            status="completed",
            files_processed=len(results),
            files_failed=len(request.file_paths) - len(results),
            results=results,
            vector_storage=vector_storage_result
        )
    except Exception as e:
        logging.error(f"Path ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/ingest/directory", response_model=IngestionResponse, tags=["Ingestion"])
async def ingest_directory(
    request: IngestDirectoryRequest,
    state: AppState = Depends(get_app_state)
):
    """Ingest all supported documents from a directory."""
    try:
        results = state.ingester.ingest_directory(
            request.directory_path,
            recursive=request.recursive
        )
        
        vector_storage_result = None
        if request.store_in_vector_db and state.vector_store:
            vector_storage_result = state.vector_store.store_documents_batch(
                results,
                namespace=request.namespace,
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap
            )
        
        return IngestionResponse(
            status="completed",
            files_processed=len(results),
            files_failed=0,
            results=results,
            vector_storage=vector_storage_result
        )
    except FileIngestionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logging.error(f"Directory ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

# === Search Endpoint ===
@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search_documents(
    request: SearchRequest,
    state: AppState = Depends(get_app_state)
):
    """Search for similar documents in the vector database."""
    if not state.vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    try:
        results = state.vector_store.search_similar(
            query=request.query,
            namespace=request.namespace,
            top_k=request.top_k
        )
        
        return SearchResponse(
            status="success",
            results=results,
            query=request.query,
            total_results=len(results)
        )
    except Exception as e:
        logging.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

# === Chat Execution Endpoints ===
@app.post("/chat/execute", response_model=ChatResponse, tags=["Chat"])
async def execute_chat(
    request: ChatRequest,
    state: AppState = Depends(get_app_state)
):
    """Execute a chat goal using the Context Engine."""
    try:
        logging.info(f"Executing chat goal: {request.goal}")
        
        final_output, trace = context_engine(
            goal=request.goal,
            client=state.openai_client,
            pc=state.pinecone_client,
            index_name=settings.pinecone_index_name,
            generation_model=settings.generation_model,
            embedding_model=settings.embedding_model,
            namespace_context=settings.namespace_context,
            namespace_knowledge=settings.namespace_knowledge
        )
        
        trace_data = {
            "goal": trace.goal,
            "status": trace.status,
            "duration": trace.duration,
            "plan": trace.plan,
            "steps": trace.steps
        } if trace else None
        
        if trace and trace.status == "Success":
            return ChatResponse(
                status="success",
                final_output=final_output,
                trace=trace_data,
                execution_time=trace.duration
            )
        else:
            return ChatResponse(
                status="failed",
                final_output=None,
                trace=trace_data,
                error=trace.status if trace else "Unknown error"
            )
            
    except Exception as e:
        logging.error(f"Chat execution failed: {e}")
        return ChatResponse(
            status="error",
            error=str(e)
        )

# === Error Handlers ===
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status": "error"}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logging.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "status": "error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload
    )
