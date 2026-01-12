# Context Engine API

A FastAPI-based service for document ingestion and AI-powered chat execution using multi-agent orchestration.

## Features

- **Document Ingestion**: Upload and process PDF, DOCX, and PPTX files (configurable size limit)
- **Vector Storage**: Automatic chunking and storage in Pinecone for semantic search
- **Multi-Agent Chat**: Execute complex goals using specialized AI agents
- **Production Ready**: Authentication, rate limiting, structured logging, error handling
- **RESTful API**: Clean, documented endpoints with OpenAPI/Swagger

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

Required environment variables:
- `OPENAI_API_KEY` - Your OpenAI API key
- `PINECONE_API_KEY` - Your Pinecone API key
- `PINECONE_INDEX_NAME` - Your Pinecone index name (optional, can use /initialize)

### 3. Run the Server

```bash
# Using the improved v2 API (recommended)
python src/main_v2.py

# Or using uvicorn directly
uvicorn src.api_v2:app --reload --host 0.0.0.0 --port 8000
```

### 4. Access API Documentation

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API Endpoints

### System

- `GET /health` - Health check and initialization status
- `POST /initialize` - Initialize/reinitialize API clients

### Ingestion

- `POST /ingest/upload` - Upload and process documents (with vector storage)
- `POST /ingest/path` - Ingest from server file paths
- `POST /ingest/directory` - Ingest entire directory

### Search

- `POST /search` - Search for similar documents in vector database

### Chat

- `POST /chat/execute` - Execute chat goal synchronously

## Usage Examples

### Initialize the API

```bash
curl -X POST "http://localhost:8000/initialize" \
  -H "Content-Type: application/json" \
  -d '{
    "index_name": "context-engine"
  }'
```

### Upload and Store Documents

```bash
curl -X POST "http://localhost:8000/ingest/upload?store_in_vector_db=true&namespace=knowledge" \
  -F "files=@document1.pdf" \
  -F "files=@document2.docx"
```

### Search Documents

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "machine learning algorithms",
    "namespace": "knowledge",
    "top_k": 5
  }'
```

### Execute Chat

```bash
curl -X POST "http://localhost:8000/chat/execute" \
  -H "Content-Type: application/json" \
  -d '{
    "goal": "Write a technical blog post about machine learning"
  }'
```

## Architecture

### Components

- **API Layer** (`api_v2.py`): FastAPI endpoints with middleware
- **Configuration** (`config.py`): Pydantic settings management
- **Middleware** (`middleware.py`): Authentication, rate limiting, logging
- **Vector Store** (`vector_store.py`): Pinecone integration with chunking
- **Chunking** (`chunking.py`): Text chunking with overlap
- **Engine** (`engine.py`): Planner and Executor for multi-agent orchestration
- **Agents** (`agents.py`): Specialized agents (Librarian, Researcher, Writer, Summarizer)
- **Ingestion** (`ingestion.py`): Document processing and text extraction
- **Helpers** (`helpers.py`): LLM calls, embeddings, security utilities
- **Registry** (`registry.py`): Agent discovery and dependency injection

### Improvements in V2

1. **Configuration Management**: Pydantic Settings for environment variables
2. **Vector Storage Pipeline**: Automatic chunking and storage in Pinecone
3. **Authentication**: API key middleware (optional)
4. **Rate Limiting**: In-memory rate limiter
5. **Request Logging**: Structured logging middleware
6. **Input Sanitization**: Automatic prompt injection detection
7. **Lifespan Management**: Proper startup/shutdown handling
8. **Error Handling**: Structured error responses
9. **Search Endpoint**: Direct vector similarity search
10. **Chunking Strategy**: Sentence-aware text chunking with overlap

## Configuration

All configuration is managed through environment variables (see `.env.example`):

### API Keys
- `OPENAI_API_KEY` - Required
- `PINECONE_API_KEY` - Required

### Models
- `GENERATION_MODEL` - Default: gpt-4
- `EMBEDDING_MODEL` - Default: text-embedding-3-small

### Security
- `API_KEYS` - Comma-separated API keys (empty = no auth)
- `RATE_LIMIT_PER_MINUTE` - Default: 10

### Storage
- `CHUNK_SIZE` - Default: 1000 characters
- `CHUNK_OVERLAP` - Default: 200 characters
- `MAX_FILE_SIZE` - Default: 20MB

## Security Features

### Authentication
Set `API_KEYS` in environment to enable API key authentication:
```bash
API_KEYS=key1,key2,key3
```

Include the key in requests:
```bash
curl -H "X-API-Key: key1" http://localhost:8000/chat/execute
```

### Rate Limiting
Configurable per-minute rate limit per IP address.

### Input Sanitization
Automatic detection of prompt injection patterns in user input.

## Production Deployment

### Using Gunicorn

```bash
gunicorn src.api_v2:app \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --access-logfile - \
  --error-logfile -
```

### Using Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY .env .env

CMD ["python", "src/main_v2.py"]
```

Build and run:
```bash
docker build -t context-engine-api .
docker run -p 8000:8000 --env-file .env context-engine-api
```

## Production Considerations

### Scalability
- Use Redis for distributed rate limiting
- Implement Celery for background tasks
- Use connection pooling for Pinecone
- Deploy with multiple workers
- Add load balancer

### Monitoring
- Add Prometheus metrics
- Implement distributed tracing (OpenTelemetry)
- Set up error tracking (Sentry)
- Monitor API performance and costs
- Track vector database usage

### Security
- Use HTTPS in production
- Implement JWT authentication
- Add request validation
- Set up CORS properly
- Use secrets management (AWS Secrets Manager, etc.)
- Enable audit logging

## Development

### Run Tests

```bash
pytest tests/ -v
```

### Code Quality

```bash
# Format code
black src/

# Lint
flake8 src/

# Type checking
mypy src/
```

## Migration from V1 to V2

V2 is backward compatible with V1 endpoints. Key differences:

1. **Auto-initialization**: Set `PINECONE_INDEX_NAME` in environment
2. **Vector storage**: Documents are automatically stored in Pinecone
3. **Configuration**: Use environment variables instead of /initialize
4. **Middleware**: Authentication and rate limiting are now built-in

To migrate:
1. Update `.env` with new configuration options
2. Change import from `api` to `api_v2`
3. Update `main.py` to `main_v2.py`
4. Test with existing clients (should work without changes)

## License

MIT
