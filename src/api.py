# api.py
# FastAPI application for document ingestion and chat execution

import logging
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime
import asyncio

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

from ingestion import DocumentIngester, FileIngestionError, MAX_FILE_SIZE
from engine import context_engine, ExecutionTrace
from utils import initialize_clients

# === Configuration ===
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Context Engine API",
    description="API for document ingestion and AI-powered chat execution",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Global State ===
class AppState:
    def __init__(self):
        self.openai_client = None
        self.pinecone_client = None
        self.index_name = None
        self.generation_model = "gpt-4"
        self.embedding_model = "text-embedding-3-small"
        self.namespace_context = "context"
        self.namespace_knowledge = "knowledge"
        self.ingester = DocumentIngester()
        self.initialized = False

app_state = AppState()

# === Dependency Injection ===
async def get_app_state():
    """Dependency to ensure clients are initialized."""
    if not app_state.initialized:
        raise HTTPException(status_code=503, detail="Service not initialized. Call /initialize first.")
    return app_state

# === Request/Response Models ===
class InitializeRequest(BaseModel):
    index_name: str = Field(..., description="Pinecone index name")
    generation_model: Optional[str] = Field("gpt-4", description="OpenAI generation model")
    embedding_model: Optional[str] = Field("text-embedding-3-small", description="OpenAI embedding model")
    namespace_context: Optional[str] = Field("context", description="Pinecone namespace for context")
    namespace_knowledge: Optional[str] = Field("knowledge", description="Pinecone namespace for knowledge")

class ChatRequest(BaseModel):
    goal: str = Field(..., description="The high-level goal for the context engine", min_length=1)
    
    @validator('goal')
    def validate_goal(cls, v):
        if len(v.strip()) == 0:
            raise ValueError("Goal cannot be empty")
        return v.strip()

class IngestPathRequest(BaseModel):
    file_paths: List[str] = Field(..., description="List of file paths to ingest", min_items=1)

class IngestDirectoryRequest(BaseModel):
    directory_path: str = Field(..., description="Directory path to ingest")
    recursive: bool = Field(False, description="Search subdirectories")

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
    errors: Optional[List[Dict[str, str]]] = None

class HealthResponse(BaseModel):
    status: str
    initialized: bool
    timestamp: str

# === Startup/Shutdown Events ===
@app.on_event("startup")
async def startup_event():
    """Initialize logging and prepare the application."""
    logging.info("🚀 Context Engine API starting up...")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup resources on shutdown."""
    logging.info("🛑 Context Engine API shutting down...")

# === Health Check ===
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health and initialization status."""
    return HealthResponse(
        status="healthy",
        initialized=app_state.initialized,
        timestamp=datetime.utcnow().isoformat()
    )

# === Initialize Endpoint ===
@app.post("/initialize", tags=["System"])
async def initialize(request: InitializeRequest):
    """
    Initialize OpenAI and Pinecone clients with configuration.
    Must be called before using ingestion or chat endpoints.
    """
    try:
        logging.info("Initializing API clients...")
        
        # Initialize clients
        openai_client, pinecone_client = initialize_clients()
        
        if not openai_client or not pinecone_client:
            raise HTTPException(status_code=500, detail="Failed to initialize API clients")
        
        # Update app state
        app_state.openai_client = openai_client
        app_state.pinecone_client = pinecone_client
        app_state.index_name = request.index_name
        app_state.generation_model = request.generation_model
        app_state.embedding_model = request.embedding_model
        app_state.namespace_context = request.namespace_context
        app_state.namespace_knowledge = request.namespace_knowledge
        app_state.initialized = True
        
        logging.info("✅ API clients initialized successfully")
        
        return {
            "status": "initialized",
            "index_name": request.index_name,
            "generation_model": request.generation_model,
            "embedding_model": request.embedding_model
        }
    except Exception as e:
        logging.error(f"Initialization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Initialization failed: {str(e)}")

# === Document Ingestion Endpoints ===
@app.post("/ingest/upload", response_model=IngestionResponse, tags=["Ingestion"])
async def upload_documents(
    files: List[UploadFile] = File(..., description="Documents to upload (PDF, DOCX, PPTX)"),
    state: AppState = Depends(get_app_state)
):
    """
    Upload and process multiple documents.
    Supports PDF, DOCX, and PPTX files up to 20MB each.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    temp_dir = None
    try:
        # Create temporary directory for uploaded files
        temp_dir = tempfile.mkdtemp()
        temp_files = []
        
        # Save uploaded files to temp directory
        for upload_file in files:
            file_path = Path(temp_dir) / upload_file.filename
            
            # Check file extension
            if file_path.suffix.lower() not in {'.pdf', '.docx', '.pptx'}:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {upload_file.filename}"
                )
            
            # Save file
            with open(file_path, 'wb') as f:
                content = await upload_file.read()
                
                # Check file size
                if len(content) > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=400,
                        detail=f"File too large: {upload_file.filename} exceeds 20MB"
                    )
                
                f.write(content)
            
            temp_files.append(str(file_path))
        
        # Process files
        logging.info(f"Processing {len(temp_files)} uploaded files...")
        results = state.ingester.ingest_multiple_files(temp_files)
        
        # Separate successful and failed results
        errors = []
        success_count = len(results)
        failed_count = len(temp_files) - success_count
        
        return IngestionResponse(
            status="completed",
            files_processed=success_count,
            files_failed=failed_count,
            results=results,
            errors=errors if errors else None
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Upload processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        # Cleanup temporary directory
        if temp_dir and Path(temp_dir).exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

@app.post("/ingest/path", response_model=IngestionResponse, tags=["Ingestion"])
async def ingest_from_path(
    request: IngestPathRequest,
    state: AppState = Depends(get_app_state)
):
    """
    Ingest documents from server file paths.
    Useful for processing files already on the server.
    """
    if not request.file_paths:
        raise HTTPException(status_code=400, detail="No file paths provided")
    
    try:
        results = state.ingester.ingest_multiple_files(request.file_paths)
        
        success_count = len(results)
        failed_count = len(request.file_paths) - success_count
        
        return IngestionResponse(
            status="completed",
            files_processed=success_count,
            files_failed=failed_count,
            results=results
        )
    except Exception as e:
        logging.error(f"Path ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/ingest/directory", response_model=IngestionResponse, tags=["Ingestion"])
async def ingest_directory(
    request: IngestDirectoryRequest,
    state: AppState = Depends(get_app_state)
):
    """
    Ingest all supported documents from a directory.
    """
    try:
        results = state.ingester.ingest_directory(request.directory_path, recursive=request.recursive)
        
        return IngestionResponse(
            status="completed",
            files_processed=len(results),
            files_failed=0,
            results=results
        )
    except FileIngestionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logging.error(f"Directory ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

# === Chat Execution Endpoints ===
@app.post("/chat/execute", response_model=ChatResponse, tags=["Chat"])
async def execute_chat(
    request: ChatRequest,
    state: AppState = Depends(get_app_state)
):
    """
    Execute a chat goal using the Context Engine.
    The engine will plan and execute the necessary steps to achieve the goal.
    """
    try:
        logging.info(f"Executing chat goal: {request.goal}")
        
        # Execute the context engine
        final_output, trace = context_engine(
            goal=request.goal,
            client=state.openai_client,
            pc=state.pinecone_client,
            index_name=state.index_name,
            generation_model=state.generation_model,
            embedding_model=state.embedding_model,
            namespace_context=state.namespace_context,
            namespace_knowledge=state.namespace_knowledge
        )
        
        # Prepare trace data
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

@app.post("/chat/execute-async", tags=["Chat"])
async def execute_chat_async(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    state: AppState = Depends(get_app_state)
):
    """
    Execute a chat goal asynchronously in the background.
    Returns immediately with a task ID for status checking.
    """
    # In production, use a proper task queue like Celery or Redis
    task_id = f"task_{datetime.utcnow().timestamp()}"
    
    def run_engine():
        try:
            context_engine(
                goal=request.goal,
                client=state.openai_client,
                pc=state.pinecone_client,
                index_name=state.index_name,
                generation_model=state.generation_model,
                embedding_model=state.embedding_model,
                namespace_context=state.namespace_context,
                namespace_knowledge=state.namespace_knowledge
            )
        except Exception as e:
            logging.error(f"Background task {task_id} failed: {e}")
    
    background_tasks.add_task(run_engine)
    
    return {
        "status": "accepted",
        "task_id": task_id,
        "message": "Task submitted for background processing"
    }

# === Error Handlers ===
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status": "error"}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logging.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "status": "error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
