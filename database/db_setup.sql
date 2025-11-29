-- Steel Futures Database Setup with pgvector
-- Run this script to set up the database

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create uploaded_files table
CREATE TABLE IF NOT EXISTS uploaded_files (
    id SERIAL PRIMARY KEY,
    filename VARCHAR(255) NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    file_size INTEGER NOT NULL,
    upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    row_count INTEGER NOT NULL,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create steel_futures_data table with vector support
CREATE TABLE IF NOT EXISTS steel_futures_data (
    id SERIAL PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES uploaded_files(id) ON DELETE CASCADE,
    date VARCHAR(50) NOT NULL,
    price DOUBLE PRECISION,
    open_price DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    volume VARCHAR(100),
    change_percent VARCHAR(50),
    content_text TEXT NOT NULL,
    embedding VECTOR(1024),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_uploaded_files_filename ON uploaded_files(filename);
CREATE INDEX IF NOT EXISTS idx_uploaded_files_upload_date ON uploaded_files(upload_date);
CREATE INDEX IF NOT EXISTS idx_steel_futures_data_file_id ON steel_futures_data(file_id);
CREATE INDEX IF NOT EXISTS idx_steel_futures_data_date ON steel_futures_data(date);
CREATE INDEX IF NOT EXISTS idx_steel_futures_data_price ON steel_futures_data(price);

-- Create HNSW index for vector similarity search
CREATE INDEX IF NOT EXISTS idx_steel_futures_embedding_hnsw 
ON steel_futures_data 
USING hnsw (embedding vector_cosine_ops);

-- Create a partial index for records with embeddings
CREATE INDEX IF NOT EXISTS idx_steel_futures_has_embedding 
ON steel_futures_data (file_id) 
WHERE embedding IS NOT NULL;

-- Create a composite index for date range queries
CREATE INDEX IF NOT EXISTS idx_steel_futures_file_date 
ON steel_futures_data (file_id, date DESC);

-- Display table structure
\d uploaded_files;
\d steel_futures_data;

-- Show created indexes
\di