from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import JSONB
from datetime import datetime
import os
from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector

load_dotenv()

# PostgreSQL connection - update with your credentials
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "password")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "steel_futures")

SQLALCHEMY_DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"

engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class UploadedFile(Base):
    __tablename__ = "uploaded_files"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    original_filename = Column(String)
    file_size = Column(Integer)
    upload_date = Column(DateTime, default=datetime.utcnow)
    row_count = Column(Integer)
    description = Column(Text, nullable=True)

class SteelFuturesData(Base):
    __tablename__ = "steel_futures_data"
    
    id = Column(Integer, primary_key=True, index=True)
    file_id = Column(Integer, index=True)
    date = Column(String, index=True)
    price = Column(Float)
    open_price = Column(Float)
    high = Column(Float)
    low = Column(Float)
    volume = Column(String, nullable=True)
    change_percent = Column(String)
    content_text = Column(Text)  # Text representation for embedding
    embedding = Column(Vector(1024))  # pgvector column for mxbai-embed-large embeddings
    created_at = Column(DateTime, default=datetime.utcnow)

# Create tables and enable pgvector extension
def init_db():
    try:
        # Enable pgvector extension
        with engine.connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()
        
        # Create tables
        Base.metadata.create_all(bind=engine)
        
        # Create HNSW index for faster similarity search
        with engine.connect() as conn:
            conn.execute("""
                CREATE INDEX IF NOT EXISTS steel_futures_embedding_hnsw_idx 
                ON steel_futures_data 
                USING hnsw (embedding vector_cosine_ops);
            """)
            conn.commit()
        
        print("✓ Database initialized with pgvector support")
    except Exception as e:
        print(f"✗ Database initialization error: {e}")

# Database dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()