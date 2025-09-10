#!/usr/bin/env python3
"""
PDF Chatbot API dengan RAG (Retrieval-Augmented Generation)
Menggunakan FastAPI, PostgreSQL + pgvector, LangChain, dan Ollama Mistral

Author: AI Assistant
Created: 2025
License: MIT
"""

import os
import io
import uuid
import json
import logging
import asyncio
from datetime import datetime
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

import requests
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check if .env file exists
if not os.path.exists('.env'):
    print("⚠️  .env file not found! Using default configuration.")
    print("📝 Create .env file for custom configuration.")
else:
    print("✅ .env file found and loaded successfully")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pdf_chatbot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Settings
class Settings(BaseSettings):
    database_url: str = Field(default="postgresql://chatbot_user:password123@localhost/pdf_chatbot", env="DATABASE_URL")
    ollama_base_url: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")
    llm_model: str = Field(default="mistral", env="LLM_MODEL")
    embedding_model: str = Field(default="all-MiniLM-L6-v2", env="EMBEDDING_MODEL")
    chunk_size: int = Field(default=500, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=100, env="CHUNK_OVERLAP")
    max_file_size: int = Field(default=10485760, env="MAX_FILE_SIZE")  # 10MB
    
    class Config:
        env_file = ".env"
        env_file_encoding = 'utf-8'

settings = Settings()

# Log loaded configuration
logger.info("=== Configuration Loaded ===")
logger.info(f"Database URL: {settings.database_url.split('@')[1] if '@' in settings.database_url else 'masked'}")
logger.info(f"Ollama URL: {settings.ollama_base_url}")
logger.info(f"LLM Model: {settings.llm_model}")
logger.info(f"Embedding Model: {settings.embedding_model}")
logger.info(f"Chunk Size: {settings.chunk_size}")
logger.info(f"Chunk Overlap: {settings.chunk_overlap}")
logger.info(f"Max File Size: {settings.max_file_size / 1024 / 1024:.1f}MB")
logger.info("==============================")

# Database setup
engine = create_engine(settings.database_url, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Models
class PDFChunk(Base):
    __tablename__ = "pdf_chunks"
    
    id = Column(Integer, primary_key=True)
    uuid = Column(String, nullable=False, index=True)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(Vector(384), nullable=False)
    page_number = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=func.now())

# Create indexes
Index('idx_pdf_chunks_uuid', PDFChunk.uuid)
Index('idx_pdf_chunks_embedding', PDFChunk.embedding, postgresql_using='ivfflat', 
      postgresql_ops={'embedding': 'vector_cosine_ops'})

class PDFProcessingStatus(Base):
    __tablename__ = "pdf_processing_status"
    
    id = Column(Integer, primary_key=True)
    uuid = Column(String, unique=True, nullable=False)
    filename = Column(String, nullable=False)
    status = Column(String, nullable=False, default='pending')  # pending, processing, completed, failed
    error_message = Column(Text)
    chunks_saved = Column(Integer, default=0)
    pages_processed = Column(Integer, default=0)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

# Pydantic models
class AskRequest(BaseModel):
    uuid: str = Field(..., description="UUID dokumen PDF")
    question: str = Field(..., min_length=1, description="Pertanyaan tentang dokumen")

class SourceInfo(BaseModel):
    text: str
    page_number: int
    similarity_score: float
    chunk_index: int

class AskResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    total_pages_referenced: int
    confidence_score: float

class UploadResponse(BaseModel):
    message: str
    uuid: str
    filename: str
    chunks_saved: int
    pages_processed: int

class HealthResponse(BaseModel):
    status: str
    database_status: bool
    ollama_status: bool

# Global variables
embedding_model = None

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Startup/Shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan"""
    # Startup
    global embedding_model
    logger.info("Starting PDF Chatbot API...")
    
    # Create tables
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
    except Exception as e:
        logger.error(f"Error creating database tables: {e}")
        raise
    
    # Load embedding model
    try:
        embedding_model = SentenceTransformer(settings.embedding_model)
        logger.info(f"Embedding model {settings.embedding_model} loaded successfully")
    except Exception as e:
        logger.error(f"Error loading embedding model: {e}")
        raise
    
    # Check Ollama connection
    try:
        response = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            logger.info("Ollama connection successful")
        else:
            logger.warning("Ollama connection failed")
    except Exception as e:
        logger.warning(f"Ollama connection error: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down PDF Chatbot API...")

# Create FastAPI app
app = FastAPI(
    title="PDF Chatbot API",
    description="RAG-based PDF Chatbot with FastAPI, PostgreSQL, and Ollama",
    version="1.0.0",
    lifespan=lifespan
)

def validate_pdf(file_content: bytes) -> bool:
    """Validate if file is a valid PDF"""
    try:
        PdfReader(io.BytesIO(file_content))
        return True
    except Exception:
        return False

def extract_text_from_pdf(file_content: bytes) -> List[Dict[str, Any]]:
    """Extract text from PDF with page information"""
    try:
        pdf_reader = PdfReader(io.BytesIO(file_content))
        pages_data = []
        
        for page_num, page in enumerate(pdf_reader.pages, 1):
            text = page.extract_text()
            if text.strip():  # Only add pages with text
                pages_data.append({
                    'page_number': page_num,
                    'text': text
                })
        
        return pages_data
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        raise HTTPException(status_code=400, detail="Error reading PDF file")

def chunk_text_by_page(pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Chunk text for each page separately"""
    text_splitter = CharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separator="\n"
    )
    
    all_chunks = []
    
    for page_data in pages_data:
        page_text = page_data['text']
        page_number = page_data['page_number']
        
        # Split text into chunks
        chunks = text_splitter.split_text(page_text)
        
        # Add metadata to each chunk
        for chunk_index, chunk in enumerate(chunks):
            if chunk.strip():  # Only add non-empty chunks
                all_chunks.append({
                    'text': chunk,
                    'page_number': page_number,
                    'chunk_index': chunk_index
                })
    
    return all_chunks

def generate_embeddings(texts: List[str]) -> np.ndarray:
    """Generate embeddings for list of texts"""
    try:
        embeddings = embedding_model.encode(texts, show_progress_bar=False)
        return embeddings
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        raise HTTPException(status_code=500, detail="Error generating embeddings")

def check_ollama_health() -> bool:
    """Check if Ollama is running and model is available"""
    try:
        # Check if Ollama is running
        response = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        if response.status_code != 200:
            return False
        
        # Check if Mistral model is available
        models = response.json().get('models', [])
        model_names = [model['name'] for model in models]
        return any(settings.llm_model in name for name in model_names)
    except Exception:
        return False

def query_ollama(prompt: str, context: str) -> str:
    """Query Ollama with context and question"""
    try:
        full_prompt = f"""Kamu adalah asisten AI yang membantu menjawab pertanyaan berdasarkan dokumen PDF.

Konteks dari dokumen:
{context}

Pertanyaan: {prompt}

Instruksi:
1. Jawab berdasarkan HANYA informasi yang ada dalam konteks di atas
2. WAJIB sebutkan nomor halaman yang menjadi sumber informasi dalam jawaban
3. Jika informasi tidak ada dalam konteks, katakan "Informasi tidak tersedia dalam dokumen"
4. Format jawaban: "Berdasarkan halaman [nomor], [jawaban]"
5. Gunakan bahasa Indonesia yang natural dan mudah dipahami

Jawaban:"""

        payload = {
            "model": settings.llm_model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "max_tokens": 500
            }
        }
        
        response = requests.post(
            f"{settings.ollama_base_url}/api/generate",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get('response', 'Tidak ada respons dari model')
        else:
            logger.error(f"Ollama API error: {response.status_code} - {response.text}")
            return "Error dalam menggenerate respons"
            
    except requests.RequestException as e:
        logger.error(f"Ollama request error: {e}")
        return "Error koneksi ke Ollama"
    except Exception as e:
        logger.error(f"Ollama query error: {e}")
        return "Error dalam query ke model"

# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status"""
    try:
        # Check database
        db = next(get_db())
        db.execute("SELECT 1")
        db_status = True
        db.close()
    except Exception:
        db_status = False
    
    # Check Ollama
    ollama_status = check_ollama_health()
    
    status = "healthy" if db_status and ollama_status else "degraded"
    
    return HealthResponse(
        status=status,
        database_status=db_status,
        ollama_status=ollama_status
    )

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(..., description="PDF file to upload"),
    uuid_param: Optional[str] = Form(None, alias="uuid")
):
    """Upload and process PDF file"""
    
    # Validate file type
    if not file.content_type == "application/pdf":
        raise HTTPException(status_code=400, detail="File harus berformat PDF")
    
    # Read file content
    file_content = await file.read()
    
    # Validate file size
    if len(file_content) > settings.max_file_size:
        raise HTTPException(
            status_code=400, 
            detail=f"File terlalu besar. Maksimal {settings.max_file_size / 1024 / 1024:.1f}MB"
        )
    
    # Validate PDF
    if not validate_pdf(file_content):
        raise HTTPException(status_code=400, detail="File PDF tidak valid")
    
    # Generate or use provided UUID
    doc_uuid = uuid_param or str(uuid.uuid4())
    
    db = next(get_db())
    try:
        # Check if UUID already exists
        existing = db.query(PDFProcessingStatus).filter(
            PDFProcessingStatus.uuid == doc_uuid
        ).first()
        
        if existing:
            raise HTTPException(status_code=409, detail="UUID sudah ada")
        
        # Create processing status record
        status_record = PDFProcessingStatus(
            uuid=doc_uuid,
            filename=file.filename,
            status='pending'
        )
        db.add(status_record)
        db.commit()
        
        # Update status to processing
        status_record.status = 'processing'
        db.commit()
        
        # Extract text from PDF
        pages_data = extract_text_from_pdf(file_content)
        
        if not pages_data:
            status_record.status = 'failed'
            status_record.error_message = 'Tidak ada teks yang dapat diekstrak dari PDF'
            db.commit()
            raise HTTPException(status_code=400, detail="Tidak ada teks dalam PDF")
        
        # Chunk text
        chunks_data = chunk_text_by_page(pages_data)
        
        if not chunks_data:
            status_record.status = 'failed'
            status_record.error_message = 'Tidak ada chunk yang dapat dibuat'
            db.commit()
            raise HTTPException(status_code=400, detail="Gagal membuat chunks dari PDF")
        
        # Generate embeddings
        chunk_texts = [chunk['text'] for chunk in chunks_data]
        embeddings = generate_embeddings(chunk_texts)
        
        # Save chunks to database
        chunks_saved = 0
        for i, chunk_data in enumerate(chunks_data):
            chunk_record = PDFChunk(
                uuid=doc_uuid,
                chunk_text=chunk_data['text'],
                embedding=embeddings[i].tolist(),
                page_number=chunk_data['page_number'],
                chunk_index=chunk_data['chunk_index']
            )
            db.add(chunk_record)
            chunks_saved += 1
        
        # Update status to completed
        status_record.status = 'completed'
        status_record.chunks_saved = chunks_saved
        status_record.pages_processed = len(pages_data)
        db.commit()
        
        logger.info(f"PDF processed successfully: {doc_uuid}, {chunks_saved} chunks, {len(pages_data)} pages")
        
        return UploadResponse(
            message="PDF berhasil diproses",
            uuid=doc_uuid,
            filename=file.filename,
            chunks_saved=chunks_saved,
            pages_processed=len(pages_data)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        if 'status_record' in locals():
            status_record.status = 'failed'
            status_record.error_message = str(e)
            db.commit()
        raise HTTPException(status_code=500, detail="Error memproses PDF")
    finally:
        db.close()

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Ask question about uploaded PDF"""
    
    db = next(get_db())
    try:
        # Check if UUID exists and is completed
        status_record = db.query(PDFProcessingStatus).filter(
            PDFProcessingStatus.uuid == request.uuid
        ).first()
        
        if not status_record:
            raise HTTPException(status_code=404, detail="UUID tidak ditemukan")
        
        if status_record.status != 'completed':
            if status_record.status == 'failed':
                raise HTTPException(
                    status_code=400, 
                    detail=f"Pemrosesan PDF gagal: {status_record.error_message}"
                )
            else:
                raise HTTPException(
                    status_code=400, 
                    detail=f"PDF masih dalam proses: {status_record.status}"
                )
        
        # Generate embedding for question
        question_embedding = generate_embeddings([request.question])[0]
        
        # Search for similar chunks using pgvector
        from sqlalchemy import text
        
        query = text("""
            SELECT chunk_text, page_number, chunk_index,
                   1 - (embedding <-> :query_embedding) as similarity_score
            FROM pdf_chunks 
            WHERE uuid = :doc_uuid 
            ORDER BY embedding <-> :query_embedding 
            LIMIT 3
        """)
        
        results = db.execute(query, {
            'query_embedding': question_embedding.tolist(),
            'doc_uuid': request.uuid
        }).fetchall()
        
        if not results:
            raise HTTPException(status_code=404, detail="Tidak ada konten yang ditemukan")
        
        # Filter results with similarity > 0.7
        relevant_chunks = [r for r in results if r.similarity_score > 0.7]
        
        if not relevant_chunks:
            return AskResponse(
                answer="Maaf, saya tidak menemukan informasi yang relevan dalam dokumen untuk menjawab pertanyaan Anda.",
                sources=[],
                total_pages_referenced=0,
                confidence_score=0.0
            )
        
        # Prepare context for LLM
        context_parts = []
        sources = []
        pages_referenced = set()
        
        for result in relevant_chunks:
            context_parts.append(f"Halaman {result.page_number}: {result.chunk_text}")
            sources.append(SourceInfo(
                text=result.chunk_text[:200] + "..." if len(result.chunk_text) > 200 else result.chunk_text,
                page_number=result.page_number,
                similarity_score=float(result.similarity_score),
                chunk_index=result.chunk_index
            ))
            pages_referenced.add(result.page_number)
        
        context = "\n\n".join(context_parts)
        
        # Query LLM
        answer = query_ollama(request.question, context)
        
        # Calculate confidence score based on similarity scores
        avg_similarity = sum(r.similarity_score for r in relevant_chunks) / len(relevant_chunks)
        confidence_score = float(avg_similarity)
        
        logger.info(f"Question answered for UUID {request.uuid}: {len(relevant_chunks)} chunks used")
        
        return AskResponse(
            answer=answer,
            sources=sources,
            total_pages_referenced=len(pages_referenced),
            confidence_score=confidence_score
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error answering question: {e}")
        raise HTTPException(status_code=500, detail="Error dalam menjawab pertanyaan")
    finally:
        db.close()

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "PDF Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "configuration": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "max_file_size_mb": settings.max_file_size / 1024 / 1024,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model
        },
        "endpoints": {
            "upload": "POST /upload - Upload PDF file",
            "ask": "POST /ask - Ask question about PDF",
            "health": "GET /health - Check API health"
        }
    }

if __name__ == "__main__":
    import uvicorn
    
    print("\n🤖 PDF Chatbot API Starting...")
    print(f"📊 Configuration: Chunk Size={settings.chunk_size}, Max File={settings.max_file_size/1024/1024:.1f}MB")
    print(f"🔗 Ollama: {settings.ollama_base_url}")
    print(f"🗄️  Database: {settings.database_url.split('@')[1] if '@' in settings.database_url else 'localhost'}")
    print("🚀 Starting server...")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )