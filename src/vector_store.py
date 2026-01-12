# vector_store.py
# Vector storage operations for Pinecone

import logging
from typing import List, Dict, Optional
import uuid
from helpers import get_embedding
from chunking import chunk_document_with_metadata

class VectorStore:
    """Handles vector storage operations with Pinecone."""
    
    def __init__(self, client, index, embedding_model: str):
        self.client = client
        self.index = index
        self.embedding_model = embedding_model
        logging.info("VectorStore initialized")
    
    def store_document(
        self,
        document: Dict,
        namespace: str,
        chunk_size: int = 1000,
        overlap: int = 200
    ) -> Dict:
        """
        Store a document in the vector database.
        
        Args:
            document: Document dict with text and metadata
            namespace: Pinecone namespace to store in
            chunk_size: Size of text chunks
            overlap: Overlap between chunks
            
        Returns:
            Dict with storage statistics
        """
        try:
            # Chunk the document
            chunks = chunk_document_with_metadata(document, chunk_size, overlap)
            
            if not chunks:
                logging.warning(f"No chunks generated for document: {document.get('file_name')}")
                return {"status": "skipped", "chunks_stored": 0}
            
            # Prepare vectors for upsert
            vectors = []
            for chunk in chunks:
                # Generate embedding
                embedding = get_embedding(
                    chunk['text'],
                    client=self.client,
                    embedding_model=self.embedding_model
                )
                
                # Create unique ID
                vector_id = f"{document.get('hash', uuid.uuid4().hex)}_{chunk['chunk_index']}"
                
                # Prepare metadata (Pinecone has size limits)
                metadata = {
                    'text': chunk['text'][:1000],  # Limit text in metadata
                    'file_name': chunk['file_name'],
                    'file_type': chunk['file_type'],
                    'chunk_index': chunk['chunk_index'],
                    'total_chunks': chunk['total_chunks'],
                    'source': chunk['file_name']
                }
                
                vectors.append({
                    'id': vector_id,
                    'values': embedding,
                    'metadata': metadata
                })
            
            # Upsert to Pinecone in batches
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self.index.upsert(vectors=batch, namespace=namespace)
            
            logging.info(
                f"Stored {len(vectors)} chunks from {document.get('file_name')} "
                f"in namespace '{namespace}'"
            )
            
            return {
                "status": "success",
                "chunks_stored": len(vectors),
                "document_id": document.get('hash')
            }
            
        except Exception as e:
            logging.error(f"Failed to store document: {e}")
            return {
                "status": "error",
                "error": str(e),
                "chunks_stored": 0
            }
    
    def store_documents_batch(
        self,
        documents: List[Dict],
        namespace: str,
        chunk_size: int = 1000,
        overlap: int = 200
    ) -> Dict:
        """
        Store multiple documents in the vector database.
        
        Args:
            documents: List of document dicts
            namespace: Pinecone namespace
            chunk_size: Size of text chunks
            overlap: Overlap between chunks
            
        Returns:
            Dict with batch storage statistics
        """
        results = []
        total_chunks = 0
        failed = 0
        
        for doc in documents:
            result = self.store_document(doc, namespace, chunk_size, overlap)
            results.append(result)
            
            if result['status'] == 'success':
                total_chunks += result['chunks_stored']
            else:
                failed += 1
        
        logging.info(
            f"Batch storage complete. Documents: {len(documents)}, "
            f"Total chunks: {total_chunks}, Failed: {failed}"
        )
        
        return {
            "documents_processed": len(documents),
            "documents_failed": failed,
            "total_chunks_stored": total_chunks,
            "results": results
        }
    
    def delete_document(self, document_hash: str, namespace: str) -> bool:
        """
        Delete all chunks of a document from the vector database.
        
        Args:
            document_hash: Hash of the document to delete
            namespace: Pinecone namespace
            
        Returns:
            True if successful
        """
        try:
            # Delete by prefix (all chunks with this hash)
            self.index.delete(
                filter={"file_hash": {"$eq": document_hash}},
                namespace=namespace
            )
            logging.info(f"Deleted document {document_hash} from namespace '{namespace}'")
            return True
        except Exception as e:
            logging.error(f"Failed to delete document: {e}")
            return False
    
    def search_similar(
        self,
        query: str,
        namespace: str,
        top_k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar documents in the vector database.
        
        Args:
            query: Search query text
            namespace: Pinecone namespace
            top_k: Number of results to return
            filter_dict: Optional metadata filter
            
        Returns:
            List of matching documents with scores
        """
        try:
            # Generate query embedding
            query_embedding = get_embedding(
                query,
                client=self.client,
                embedding_model=self.embedding_model
            )
            
            # Search
            results = self.index.query(
                vector=query_embedding,
                namespace=namespace,
                top_k=top_k,
                include_metadata=True,
                filter=filter_dict
            )
            
            matches = []
            for match in results.get('matches', []):
                matches.append({
                    'id': match['id'],
                    'score': match['score'],
                    'metadata': match.get('metadata', {})
                })
            
            logging.info(f"Found {len(matches)} similar documents")
            return matches
            
        except Exception as e:
            logging.error(f"Search failed: {e}")
            return []


logging.info("✅ Vector store module loaded.")
