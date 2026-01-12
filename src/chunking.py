# chunking.py
# Text chunking utilities for document processing

import logging
from typing import List, Dict
import re

def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    preserve_sentences: bool = True
) -> List[str]:
    """
    Split text into overlapping chunks for better retrieval.
    
    Args:
        text: The text to chunk
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of characters to overlap between chunks
        preserve_sentences: Try to break at sentence boundaries
        
    Returns:
        List of text chunks
    """
    if not text or len(text) <= chunk_size:
        return [text] if text else []
    
    chunks = []
    
    if preserve_sentences:
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence exceeds chunk_size, save current chunk
            if current_size + sentence_size > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                
                # Keep overlap sentences
                overlap_text = ' '.join(current_chunk)
                if len(overlap_text) > overlap:
                    # Find sentences that fit in overlap
                    overlap_sentences = []
                    overlap_size = 0
                    for s in reversed(current_chunk):
                        if overlap_size + len(s) <= overlap:
                            overlap_sentences.insert(0, s)
                            overlap_size += len(s)
                        else:
                            break
                    current_chunk = overlap_sentences
                    current_size = overlap_size
                else:
                    current_chunk = []
                    current_size = 0
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
    else:
        # Simple character-based chunking
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
    
    logging.info(f"Split text into {len(chunks)} chunks")
    return chunks


def chunk_document_with_metadata(
    document: Dict,
    chunk_size: int = 1000,
    overlap: int = 200
) -> List[Dict]:
    """
    Chunk a document and preserve metadata for each chunk.
    
    Args:
        document: Document dict with 'text' and metadata fields
        chunk_size: Maximum size of each chunk
        overlap: Overlap between chunks
        
    Returns:
        List of chunk dicts with text and metadata
    """
    text = document.get('text', '')
    chunks = chunk_text(text, chunk_size, overlap)
    
    chunked_documents = []
    for i, chunk in enumerate(chunks):
        chunk_doc = {
            'text': chunk,
            'chunk_index': i,
            'total_chunks': len(chunks),
            'file_name': document.get('file_name'),
            'file_path': document.get('file_path'),
            'file_type': document.get('file_type'),
            'file_hash': document.get('hash'),
        }
        chunked_documents.append(chunk_doc)
    
    return chunked_documents


logging.info("✅ Chunking utilities loaded.")
