# ingestion.py
# File ingestion module for PDF, DOCX, and PPTX documents

import logging
import os
from pathlib import Path
from typing import List, Dict, Optional
import hashlib

# Document parsing libraries
try:
    from pypdf import PdfReader
    from docx import Document
    from pptx import Presentation
except ImportError:
    logging.warning("Document parsing libraries not installed. Run: pip install pypdf python-docx python-pptx")

# Constants
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB in bytes
SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.pptx'}

class FileIngestionError(Exception):
    """Custom exception for file ingestion errors."""
    pass

class DocumentIngester:
    """Handles ingestion of multiple document types with size validation."""
    
    def __init__(self, max_file_size: int = MAX_FILE_SIZE):
        self.max_file_size = max_file_size
        logging.info(f"DocumentIngester initialized. Max file size: {max_file_size / (1024*1024):.1f}MB")
    
    def validate_file(self, file_path: str) -> None:
        """Validates file existence, extension, and size."""
        path = Path(file_path)
        
        if not path.exists():
            raise FileIngestionError(f"File not found: {file_path}")
        
        if not path.is_file():
            raise FileIngestionError(f"Path is not a file: {file_path}")
        
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise FileIngestionError(
                f"Unsupported file type: {path.suffix}. "
                f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
        
        file_size = path.stat().st_size
        if file_size > self.max_file_size:
            raise FileIngestionError(
                f"File too large: {file_size / (1024*1024):.2f}MB. "
                f"Maximum allowed: {self.max_file_size / (1024*1024):.1f}MB"
            )
        
        logging.info(f"File validated: {path.name} ({file_size / 1024:.1f}KB)")
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extracts text from PDF file."""
        logging.info(f"Extracting text from PDF: {file_path}")
        try:
            reader = PdfReader(file_path)
            text_parts = []
            
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text.strip():
                    text_parts.append(f"--- Page {page_num} ---\n{text}")
            
            full_text = "\n\n".join(text_parts)
            logging.info(f"Extracted {len(reader.pages)} pages from PDF")
            return full_text
        except Exception as e:
            raise FileIngestionError(f"Failed to extract PDF text: {e}")
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extracts text from DOCX file."""
        logging.info(f"Extracting text from DOCX: {file_path}")
        try:
            doc = Document(file_path)
            text_parts = []
            
            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text)
            
            full_text = "\n\n".join(text_parts)
            logging.info(f"Extracted {len(doc.paragraphs)} paragraphs from DOCX")
            return full_text
        except Exception as e:
            raise FileIngestionError(f"Failed to extract DOCX text: {e}")
    
    def extract_text_from_pptx(self, file_path: str) -> str:
        """Extracts text from PPTX file."""
        logging.info(f"Extracting text from PPTX: {file_path}")
        try:
            prs = Presentation(file_path)
            text_parts = []
            
            for slide_num, slide in enumerate(prs.slides, 1):
                slide_text = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        slide_text.append(shape.text)
                
                if slide_text:
                    text_parts.append(f"--- Slide {slide_num} ---\n" + "\n".join(slide_text))
            
            full_text = "\n\n".join(text_parts)
            logging.info(f"Extracted {len(prs.slides)} slides from PPTX")
            return full_text
        except Exception as e:
            raise FileIngestionError(f"Failed to extract PPTX text: {e}")
    
    def ingest_file(self, file_path: str) -> Dict[str, any]:
        """
        Ingests a single file and returns extracted content with metadata.
        
        Returns:
            Dictionary containing:
            - file_name: Name of the file
            - file_path: Full path to the file
            - file_type: File extension
            - file_size: Size in bytes
            - text: Extracted text content
            - hash: SHA256 hash of the file
        """
        self.validate_file(file_path)
        
        path = Path(file_path)
        file_type = path.suffix.lower()
        
        # Extract text based on file type
        if file_type == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_type == '.docx':
            text = self.extract_text_from_docx(file_path)
        elif file_type == '.pptx':
            text = self.extract_text_from_pptx(file_path)
        else:
            raise FileIngestionError(f"Unsupported file type: {file_type}")
        
        # Generate file hash for deduplication
        with open(file_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        
        result = {
            'file_name': path.name,
            'file_path': str(path.absolute()),
            'file_type': file_type,
            'file_size': path.stat().st_size,
            'text': text,
            'hash': file_hash,
            'char_count': len(text),
            'word_count': len(text.split())
        }
        
        logging.info(
            f"Successfully ingested {path.name}: "
            f"{result['char_count']} chars, {result['word_count']} words"
        )
        
        return result
    
    def ingest_multiple_files(self, file_paths: List[str]) -> List[Dict[str, any]]:
        """
        Ingests multiple files and returns a list of results.
        
        Args:
            file_paths: List of file paths to ingest
            
        Returns:
            List of dictionaries containing extracted content and metadata
        """
        logging.info(f"Starting batch ingestion of {len(file_paths)} files...")
        results = []
        errors = []
        
        for file_path in file_paths:
            try:
                result = self.ingest_file(file_path)
                results.append(result)
            except FileIngestionError as e:
                error_msg = f"Error processing {file_path}: {e}"
                logging.error(error_msg)
                errors.append({'file_path': file_path, 'error': str(e)})
            except Exception as e:
                error_msg = f"Unexpected error processing {file_path}: {e}"
                logging.error(error_msg)
                errors.append({'file_path': file_path, 'error': str(e)})
        
        logging.info(
            f"Batch ingestion complete. "
            f"Success: {len(results)}, Failed: {len(errors)}"
        )
        
        if errors:
            logging.warning(f"Failed files: {errors}")
        
        return results
    
    def ingest_directory(self, directory_path: str, recursive: bool = False) -> List[Dict[str, any]]:
        """
        Ingests all supported files from a directory.
        
        Args:
            directory_path: Path to directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of dictionaries containing extracted content and metadata
        """
        path = Path(directory_path)
        
        if not path.exists() or not path.is_dir():
            raise FileIngestionError(f"Invalid directory: {directory_path}")
        
        # Find all supported files
        if recursive:
            file_paths = [
                str(f) for ext in SUPPORTED_EXTENSIONS 
                for f in path.rglob(f"*{ext}")
            ]
        else:
            file_paths = [
                str(f) for ext in SUPPORTED_EXTENSIONS 
                for f in path.glob(f"*{ext}")
            ]
        
        logging.info(f"Found {len(file_paths)} supported files in {directory_path}")
        
        return self.ingest_multiple_files(file_paths)


# Convenience function for quick usage
def ingest_documents(file_paths: List[str], max_file_size: int = MAX_FILE_SIZE) -> List[Dict[str, any]]:
    """
    Convenience function to ingest multiple documents.
    
    Args:
        file_paths: List of file paths to ingest
        max_file_size: Maximum file size in bytes (default: 20MB)
        
    Returns:
        List of dictionaries containing extracted content and metadata
    """
    ingester = DocumentIngester(max_file_size=max_file_size)
    return ingester.ingest_multiple_files(file_paths)


logging.info("✅ Document ingestion module loaded.")
