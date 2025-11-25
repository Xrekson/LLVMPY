from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
import json
import asyncio
import ollama
from classes.steel_futures_qa import SteelFuturesQA
from classes.context_model import ContextModel
from pydantic import BaseModel

app = FastAPI(title="Steel Futures QA System", version="4.0.0")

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

@app.get("/")
async def root():
    return {
        "message": "Steel Futures QA System with Fetch Streaming",
        "status": "ready",
        "model_info": qa_model.get_model_info()
    }

@app.post("/upload-csv/")
async def upload_csv(file: UploadFile = File(...)):
    """Upload and process CSV file"""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Load data into the model
        qa_model.load_data(df)
        
        model_info = qa_model.get_model_info()
        
        return {
            "message": "CSV uploaded and processed successfully",
            "file_name": file.filename,
            "data_info": model_info["data_info"]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing CSV: {str(e)}")

@app.get("/model-info/")
async def get_model_info():
    """Get information about the loaded models and data"""
    return qa_model.get_model_info()

async def generate_streaming_response(question: str, top_k: int = 5, temperature: float = 0.1):
    """Generate streaming response for SSE"""
    if not question or not question.strip():
        yield f"data: {json.dumps({'type': 'error', 'error': 'Question cannot be empty'})}\n\n"
        return
    
    try:
        # First, get the relevant context (this is fast)
        context = qa_model.find_relevant_context(question, top_k=top_k)
        
        # Send context info first
        yield f"data: {json.dumps({'type': 'context', 'context_rows': top_k, 'message': 'Context retrieved successfully'})}\n\n"
        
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

@app.post("/query-stream")
async def query_data_stream(request: QueryRequest):
    """Stream questions about the steel futures data using Server-Sent Events with POST JSON body"""
    return StreamingResponse(
        generate_streaming_response(
            question=request.question,
            top_k=request.top_k,
            temperature=request.temperature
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

# Alternative endpoint using query parameters (for backward compatibility)
@app.post("/query-stream-legacy")
async def query_data_stream_legacy(question: str, top_k: int = 5, temperature: float = 0.1):
    """Legacy endpoint using query parameters"""
    return StreamingResponse(
        generate_streaming_response(question, top_k, temperature),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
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
            temperature=request.temperature
        )
        
        return {
            "question": request.question,
            "success": result["success"],
            "answer": result["answer"],
            "model_used": result.get("model_used", "unknown"),
            "embedding_model_used": result.get("embedding_model_used", "unknown"),
            "context_rows_used": result.get("context_rows_used", 0),
            "error": result.get("error")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.post("/clear-cache/")
async def clear_cache():
    """Clear the embedding cache"""
    qa_model.clear_cache()
    return {"message": "Embedding cache cleared successfully"}

@app.get("/sample-questions/")
async def get_sample_questions():
    """Get sample questions to try"""
    return {
        "sample_questions": [
            "What was the highest price in the dataset and when did it occur?",
            "What is the current price trend over the last month?",
            "Identify the three largest price drops and when they happened",
            "How has the price changed from the beginning to the end of the dataset?",
            "What is the average price over the entire period?",
            "Show me periods of high volatility in the data",
            "What is the current price and how does it compare to the historical maximum?",
            "Are there any seasonal patterns in the price data?",
            "What was the price on specific date [insert date]?",
            "How many times did the price drop more than 2% in a single day?"
        ]
    }

# Health check endpoint
@app.get("/health/")
async def health_check():
    """Health check for the service"""
    model_info = qa_model.get_model_info()
    return {
        "status": "healthy",
        "models_loaded": model_info["data_loaded"],
        "embedding_model": model_info["embedding_model"],
        "llm_model": model_info["llm_model"]
    }

# Handle preflight OPTIONS requests
@app.options("/query-stream")
async def options_query_stream():
    return JSONResponse(content={"message": "OK"}, status_code=200)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)