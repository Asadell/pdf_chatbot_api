# PDF Chatbot API

REST API berbasis FastAPI untuk chatbot PDF menggunakan RAG (Retrieval-Augmented Generation) dengan PostgreSQL, pgvector, LangChain, dan Ollama Mistral.

## 🚀 Features

- **Upload PDF**: Proses PDF dan simpan chunks dengan embeddings ke PostgreSQL
- **Ask Questions**: Tanya jawab tentang konten PDF dengan referensi halaman
- **Vector Search**: Pencarian semantic menggunakan pgvector cosine similarity
- **Local LLM**: Menggunakan Ollama Mistral tanpa API key external
- **Page References**: Jawaban menyertakan nomor halaman sumber
- **Status Tracking**: Monitor status pemrosesan PDF
- **Health Check**: Monitoring kesehatan API, database, dan Ollama

## 🛠 Tech Stack

- **FastAPI** - REST API framework
- **PostgreSQL + pgvector** - Database dengan vector extension
- **LangChain + pypdf** - PDF processing dan chunking
- **sentence-transformers** - Generate embeddings (all-MiniLM-L6-v2)
- **Ollama + Mistral** - Local LLM untuk menjawab pertanyaan
- **SQLAlchemy** - ORM untuk database operations

## 📋 Prerequisites

- Python 3.10+
- PostgreSQL 12+
- WSL Ubuntu (untuk development)
- Git

## 🚀 Quick Setup untuk WSL Ubuntu

### 1. Install System Dependencies

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install PostgreSQL
sudo apt install postgresql postgresql-contrib python3 python3-pip python3-venv curl -y

# Start PostgreSQL
sudo service postgresql start

# Make PostgreSQL start automatically
sudo systemctl enable postgresql
```

### 2. Setup Database

```bash
# Switch to postgres user and create database
sudo -u postgres createdb pdf_chatbot

# Create user
sudo -u postgres psql -c "CREATE USER chatbot_user WITH PASSWORD 'password123';"

# Grant privileges
sudo -u postgres psql -c "GRANT ALL PRIVILEGES ON DATABASE pdf_chatbot TO chatbot_user;"

# Install pgvector extension
sudo -u postgres psql -d pdf_chatbot -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 3. Install Ollama

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull Mistral model (will take some time)
ollama pull mistral

# Verify installation
ollama --version
```

### 4. Setup Python Environment

```bash
# Clone atau copy files ke directory project
mkdir pdf-chatbot-api
cd pdf-chatbot-api

# Copy semua files (main.py, requirements.txt, .env, setup.sql) ke directory ini

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 5. Run Database Setup

```bash
# Run setup SQL
sudo -u postgres psql -d pdf_chatbot -f setup.sql
```

### 6. Run the Application

```bash
# Terminal 1: Start Ollama
ollama serve

# Terminal 2: Run API (in project directory)
source venv/bin/activate
python main.py
```

API akan running di: `http://localhost:8000`

Docs tersedia di: `http://localhost:8000/docs`

## 📚 API Endpoints

### 1. Upload PDF

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.pdf" \
  -F "uuid=test-doc-123"
```

**Response:**

```json
{
  "message": "PDF berhasil diproses",
  "uuid": "test-doc-123",
  "filename": "document.pdf",
  "chunks_saved": 45,
  "pages_processed": 12
}
```

### 2. Ask Question

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "uuid": "test-doc-123",
    "question": "Apa itu machine learning?"
  }'
```

**Response:**

```json
{
  "answer": "Berdasarkan halaman 3 dan 5, machine learning adalah...",
  "sources": [
    {
      "text": "Machine learning adalah subset dari AI...",
      "page_number": 3,
      "similarity_score": 0.92,
      "chunk_index": 1
    }
  ],
  "total_pages_referenced": 2,
  "confidence_score": 0.87
}
```

### 3. Health Check

```bash
curl -X GET "http://localhost:8000/health"
```

**Response:**

```json
{
  "status": "healthy",
  "database_status": true,
  "ollama_status": true
}
```

## 🔧 Configuration

Edit file `.env` untuk konfigurasi:

```env
DATABASE_URL=postgresql://chatbot_user:password123@localhost/pdf_chatbot
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=mistral
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=100
MAX_FILE_SIZE=10485760
```

## 📁 Project Structure

```
pdf-chatbot-api/
├── main.py              # Main application file
├── requirements.txt     # Python dependencies
├── .env                # Environment variables
├── setup.sql           # Database setup script
├── README.md           # This file
├── pdf_chatbot.log     # Application logs
└── venv/               # Virtual environment
```

## 🐛 Troubleshooting

### Database Connection Error

```bash
# Check if PostgreSQL is running
sudo service postgresql status

# Restart PostgreSQL
sudo service postgresql restart
```

### Ollama Not Working

```bash
# Check if Ollama is running
ollama list

# Restart Ollama
ollama serve

# Check if Mistral model exists
ollama pull mistral
```

### Permission Denied Errors

```bash
# Fix PostgreSQL permissions
sudo -u postgres psql -d pdf_chatbot -c "GRANT ALL ON SCHEMA public TO chatbot_user;"
sudo -u postgres psql -d pdf_chatbot -c "GRANT ALL ON ALL TABLES IN SCHEMA public TO chatbot_user;"
```

### Memory Issues

```bash
# If embedding model fails to load, try:
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## 📊 Performance Tips

1. **Large PDFs**: Untuk PDF besar (>50 halaman), proses upload mungkin memakan waktu 1-2 menit
2. **Embedding Model**: Model `all-MiniLM-L6-v2` optimal untuk performa dan akurasi
3. **Chunk Size**: Default 500 karakter dengan overlap 100 memberikan hasil terbaik
4. **Database**: Index otomatis dibuat untuk performa query optimal

## 🔒 Security Notes

- Database credentials harus diganti untuk production
- API tidak memiliki authentication - tambahkan untuk production
- File upload size limited ke 10MB - adjust sesuai kebutuhan
- CORS tidak dikonfigurasi - tambahkan jika dibutuhkan frontend

## 📝 Logs

Application logs tersimpan di `pdf_chatbot.log` dengan format:

```
2025-01-XX XX:XX:XX - root - INFO - PDF processed successfully: uuid-123, 45 chunks, 12 pages
```

## 🤝 Contributing

1. Fork repository
2. Create feature branch
3. Make changes
4. Test thoroughly
5. Submit pull request

## 📄 License

MIT License - see LICENSE file for details
