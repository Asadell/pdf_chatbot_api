-- PDF Chatbot Database Setup Script
-- Run this script in PostgreSQL database: pdf_chatbot

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create pdf_chunks table for storing document chunks and embeddings
CREATE TABLE IF NOT EXISTS pdf_chunks (
    id SERIAL PRIMARY KEY,
    uuid TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    page_number INTEGER NOT NULL,    -- Store page number (starts from 1)
    chunk_index INTEGER NOT NULL,    -- Index of chunk within page
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create pdf_processing_status table for tracking upload status
CREATE TABLE IF NOT EXISTS pdf_processing_status (
    id SERIAL PRIMARY KEY,
    uuid TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',  -- pending, processing, completed, failed
    error_message TEXT,
    chunks_saved INTEGER DEFAULT 0,
    pages_processed INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for performance optimization
CREATE INDEX IF NOT EXISTS idx_pdf_chunks_uuid ON pdf_chunks(uuid);
CREATE INDEX IF NOT EXISTS idx_pdf_chunks_page ON pdf_chunks(page_number);
CREATE INDEX IF NOT EXISTS idx_pdf_chunks_embedding ON pdf_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE INDEX IF NOT EXISTS idx_pdf_status_uuid ON pdf_processing_status(uuid);
CREATE INDEX IF NOT EXISTS idx_pdf_status_status ON pdf_processing_status(status);

-- Grant permissions to chatbot_user
GRANT ALL PRIVILEGES ON TABLE pdf_chunks TO chatbot_user;
GRANT ALL PRIVILEGES ON TABLE pdf_processing_status TO chatbot_user;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO chatbot_user;

-- Create function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create trigger for pdf_processing_status table
DROP TRIGGER IF EXISTS update_pdf_processing_status_updated_at ON pdf_processing_status;
CREATE TRIGGER update_pdf_processing_status_updated_at
    BEFORE UPDATE ON pdf_processing_status
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Insert sample test data (optional - can be removed for production)
-- INSERT INTO pdf_processing_status (uuid, filename, status) 
-- VALUES ('test-uuid-1', 'sample.pdf', 'pending');

-- Display table information
\dt+ pdf_chunks;
\dt+ pdf_processing_status;

-- Display indexes
\di pdf_chunks;
\di pdf_processing_status;

-- Verify pgvector extension
SELECT * FROM pg_extension WHERE extname = 'vector';

PRINT 'Database setup completed successfully!';
PRINT 'Tables created: pdf_chunks, pdf_processing_status';
PRINT 'Indexes created for optimal performance';
PRINT 'Permissions granted to chatbot_user';