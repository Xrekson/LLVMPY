from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
import json
import asyncio
import ollama
from sqlalchemy.orm import Session
from typing import List, Optional
import os
from dotenv import load_dotenv

from classes.steel_futures_qa import SteelFuturesQA
from classes.context_model import ContextModel
from database.database import get_db, UploadedFile, SteelFuturesData, SessionLocal, init_db
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Steel Futures QA System", version="6.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the model instance
qa_model: ContextModel = SteelFuturesQA()

# Pydantic models for request bodies
class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    temperature: float = 0.1
    use_vector_search: bool = True

class FileInfoResponse(BaseModel):
    id: int
    filename: str
    original_filename: str
    file_size: int
    upload_date: str
    row_count: int
    description: Optional[str] = None

class EmbeddingStatsResponse(BaseModel):
    total_records: int
    records_with_embeddings: int
    coverage_percentage: float

@app.get("/")
async def root():
    return {
        "message": "Steel Futures QA System with PostgreSQL & pgvector",
        "status": "ready",
        "model_info": qa_model.get_model_info(),
        "database": "PostgreSQL with pgvector"
    }

@app.post("/upload-csv/")
async def upload_csv(
    file: UploadFile = File(...), 
    description: str = None,
    generate_embeddings: bool = Query(True, description="Generate and store embeddings in pgvector"),
    db: Session = Depends(get_db)
):
    """Upload and process CSV file, store in PostgreSQL with optional embeddings"""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    try:
        contents = await file.read()
        file_size = len(contents)
        
        # Read CSV into DataFrame
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        row_count = len(df)
        
        # Store file metadata
        db_file = UploadedFile(
            filename=file.filename,
            original_filename=file.filename,
            file_size=file_size,
            row_count=row_count,
            description=description
        )
        db.add(db_file)
        db.commit()
        db.refresh(db_file)
        
        # Store data rows
        for _, row in df.iterrows():
            # Convert price values to float (handle comma separators)
            def convert_price(price_str):
                if isinstance(price_str, str):
                    return float(price_str.replace(',', ''))
                return float(price_str)
            content_text = f"Date: {row['Date']}, Price: {row['Price']}, Open: {row['Open']}, High: {row['High']}, Low: {row['Low']}, Volume: {row.get('Vol.', 'N/A')}, Change %: {row['Change %']}"
            
            db_data = SteelFuturesData(
                file_id=db_file.id,
                date=row['Date'],
                price=convert_price(row['Price']),
                open_price=convert_price(row['Open']),
                high=convert_price(row['High']),
                low=convert_price(row['Low']),
                volume=str(row.get('Vol.', '')).split("K")[0],
                change_percent=row['Change %'],
                content_text=content_text
                # embedding will be added later if generate_embeddings is True
            )
            print(db_data.volume)
            db.add(db_data)
        
        db.commit()
        
        # Load the data into the model
        qa_model.load_data(df, file_id=db_file.id)
        
        # Generate and store embeddings if requested
        if generate_embeddings:
            qa_model.store_embeddings_in_db(db)
        
        model_info = qa_model.get_model_info()
        
        return {
            "message": "CSV uploaded and stored in PostgreSQL successfully",
            "file_id": db_file.id,
            "embeddings_generated": generate_embeddings,
            "file_info": {
                "filename": db_file.filename,
                "original_filename": db_file.original_filename,
                "file_size": db_file.file_size,
                "upload_date": db_file.upload_date.isoformat(),
                "row_count": db_file.row_count,
                "description": db_file.description
            },
            "data_info": model_info["data_info"]
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error processing CSV: {str(e)}")

@app.post("/generate-embeddings/{file_id}")
async def generate_embeddings_for_file(file_id: int, db: Session = Depends(get_db)):
    """Generate and store embeddings for a specific file"""
    try:
        # Load the file data first
        qa_model.load_from_database(db, file_id)
        
        # Generate and store embeddings
        qa_model.store_embeddings_in_db(db)
        
        # Get embedding statistics
        total_records = db.query(SteelFuturesData).filter(SteelFuturesData.file_id == file_id).count()
        records_with_embeddings = db.query(SteelFuturesData).filter(
            SteelFuturesData.file_id == file_id,
            SteelFuturesData.embedding.isnot(None)
        ).count()
        
        return {
            "message": f"Embeddings generated and stored for file {file_id}",
            "file_id": file_id,
            "embedding_stats": {
                "total_records": total_records,
                "records_with_embeddings": records_with_embeddings,
                "coverage_percentage": round((records_with_embeddings / total_records) * 100, 2) if total_records > 0 else 0
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating embeddings: {str(e)}")

@app.get("/embedding-stats/{file_id}", response_model=EmbeddingStatsResponse)
async def get_embedding_stats(file_id: int, db: Session = Depends(get_db)):
    """Get embedding statistics for a file"""
    total_records = db.query(SteelFuturesData).filter(SteelFuturesData.file_id == file_id).count()
    records_with_embeddings = db.query(SteelFuturesData).filter(
        SteelFuturesData.file_id == file_id,
        SteelFuturesData.embedding.isnot(None)
    ).count()
    
    coverage_percentage = round((records_with_embeddings / total_records) * 100, 2) if total_records > 0 else 0
    
    return {
        "total_records": total_records,
        "records_with_embeddings": records_with_embeddings,
        "coverage_percentage": coverage_percentage
    }

@app.get("/vector-search-test/")
async def test_vector_search(
    query: str = Query(..., description="Test query for vector search"),
    file_id: int = Query(None, description="File ID to search in"),
    top_k: int = Query(5, description="Number of results to return"),
    db: Session = Depends(get_db)
):
    """Test PostgreSQL vector search directly"""
    try:
        if file_id:
            qa_model.load_from_database(db, file_id)
        
        context = qa_model.find_relevant_context_vector_search(db, query, top_k)
        
        return {
            "query": query,
            "file_id": file_id or qa_model.get_current_file_id(),
            "top_k": top_k,
            "results_count": len(context.split('\n\n')) if context else 0,
            "context_preview": context[:500] + "..." if len(context) > 500 else context
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector search test failed: {str(e)}")

# ... (keep all the existing endpoints from previous implementation, but update QueryRequest usage)

@app.post("/query-stream")
async def query_data_stream(request: QueryRequest):
    """Stream questions about the steel futures data using vector search"""
    return StreamingResponse(
        generate_streaming_response(
            question=request.question,
            top_k=request.top_k,
            temperature=request.temperature,
            use_vector_search=request.use_vector_search
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
            "Access-Control-Allow-Methods": "POST, OPTIONS"
        }
    )

@app.post("/query")
async def query_data(request: QueryRequest):
    """Ask questions about the steel futures data (non-streaming version)"""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        result = qa_model.query(
            question=request.question, 
            top_k=request.top_k, 
            temperature=request.temperature,
            use_vector_search=request.use_vector_search
        )
        
        return {
            "question": request.question,
            "success": result["success"],
            "answer": result["answer"],
            "model_used": result.get("model_used", "unknown"),
            "embedding_model_used": result.get("embedding_model_used", "unknown"),
            "context_rows_used": result.get("context_rows_used", 0),
            "file_id": result.get("file_id"),
            "used_vector_search": result.get("used_vector_search", False),
            "error": result.get("error")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

# Update the streaming response generator
async def generate_streaming_response(question: str, top_k: int = 5, temperature: float = 0.1, use_vector_search: bool = True):
    """Generate streaming response for SSE with vector search"""
    if not question or not question.strip():
        yield f"data: {json.dumps({'type': 'error', 'error': 'Question cannot be empty'})}\n\n"
        return
    
    try:
        # First, get the relevant context using vector search
        context = qa_model.find_relevant_context(question, top_k=top_k, use_vector_search=use_vector_search)
        
        # Send context info first
        yield f"data: {json.dumps({'type': 'context', 'context_rows': top_k, 'message': 'Context retrieved using vector search', 'used_vector_search': use_vector_search})}\n\n"
        
        prompt = f"""Based on the following steel futures data, please answer the question:

CONTEXT DATA:
{context}

QUESTION: {question}

Please provide a detailed, accurate answer based strictly on the data provided. 
Focus on numerical trends, specific dates, price movements, and percentage changes.
If the exact answer cannot be determined from the context, please state what information is available."""

        # Stream the response from Ollama
        stream = ollama.generate(
            model=qa_model.llm_model,
            prompt=prompt,
            stream=True,
            options={
                'temperature': temperature,
                'top_k': 40,
                'top_p': 0.9,
                'num_ctx': 4096
            }
        )
        
        full_response = ""
        
        # Stream each chunk
        for chunk in stream:
            if 'response' in chunk:
                response_text = chunk['response']
                full_response += response_text
                
                # Send each chunk as a separate event
                yield f"data: {json.dumps({'type': 'chunk', 'content': response_text})}\n\n"
                
                # Small delay to make streaming visible
                await asyncio.sleep(0.01)
        
        # Send completion event
        yield f"data: {json.dumps({'type': 'complete', 'full_response': full_response})}\n\n"
        
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

# ... (keep all other existing endpoints)

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize database and load latest data on startup"""
    try:
        # Initialize PostgreSQL with pgvector
        init_db()
        
        # Load the most recent file from database
        db = SessionLocal()
        qa_model.load_from_database(db)
        db.close()
        print("✓ PostgreSQL with pgvector initialized and latest data loaded")
    except Exception as e:
        print(f"⚠ Could not load data from database on startup: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)