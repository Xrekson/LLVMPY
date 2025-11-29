import pandas as pd
import numpy as np
import ollama
from typing import List, Dict, Any, Generator
from classes.context_model import ContextModel
from database.database import SteelFuturesData
from sqlalchemy.orm import Session
from sqlalchemy import text

class SteelFuturesQA(ContextModel):
    """Concrete implementation for Steel Futures data analysis with PostgreSQL and pgvector"""
    
    def __init__(self, embed_model: str = "mxbai-embed-large", llm_model: str = "deepseek-r1:7b"):
        self.embed_model = embed_model
        self.llm_model = llm_model
        self.data = None
        self.current_file_id = None
        self.embeddings_cache = {}
        self._verify_models()
    
    def _verify_models(self) -> None:
        """Verify that required models are available"""
        try:
            # Check if embedding model is available
            ollama.embeddings(model=self.embed_model, prompt="test")
            print(f"✓ Embedding model '{self.embed_model}' is available")
        except Exception as e:
            print(f"✗ Error with embedding model '{self.embed_model}': {e}")
            raise
        
        try:
            # Check if LLM model is available
            ollama.generate(model=self.llm_model, prompt="test")
            print(f"✓ LLM model '{self.llm_model}' is available")
        except Exception as e:
            print(f"✗ Error with LLM model '{self.llm_model}': {e}")
            raise
    
    def load_data(self, data: pd.DataFrame, file_id: int = None) -> None:
        """Load and prepare steel futures data"""
        required_columns = ['Date', 'Price', 'Open', 'High', 'Low', 'Change %']
        
        if not all(col in data.columns for col in required_columns):
            missing = [col for col in required_columns if col not in data.columns]
            raise ValueError(f"Missing required columns: {missing}")
        
        self.data = data
        self.current_file_id = file_id
        print(f"✓ Loaded {len(data)} rows of steel futures data")
        
        # Pre-process numeric columns
        self._preprocess_data()
    
    def load_from_database(self, db: Session, file_id: int = None) -> None:
        """Load data from PostgreSQL database"""
        try:
            query = db.query(SteelFuturesData)
            
            if file_id:
                query = query.filter(SteelFuturesData.file_id == file_id)
                self.current_file_id = file_id
            else:
                # Load the most recent file
                latest_file = db.query(SteelFuturesData.file_id).order_by(
                    SteelFuturesData.created_at.desc()
                ).first()
                if latest_file:
                    file_id = latest_file[0]
                    self.current_file_id = file_id
                    query = query.filter(SteelFuturesData.file_id == file_id)
            
            records = query.order_by(SteelFuturesData.date.desc()).all()
            
            if not records:
                raise ValueError("No data found in database")
            
            # Convert to DataFrame
            data_list = []
            for record in records:
                data_list.append({
                    'Date': record.date,
                    'Price': record.price,
                    'Open': record.open_price,
                    'High': record.high,
                    'Low': record.low,
                    'Vol.': record.volume,
                    'Change %': record.change_percent,
                    'content_text': record.content_text
                })
            
            self.data = pd.DataFrame(data_list)
            print(f"✓ Loaded {len(self.data)} rows from PostgreSQL (file_id: {file_id})")
            
            # Pre-process data
            self._preprocess_data()
            
        except Exception as e:
            raise ValueError(f"Error loading data from database: {str(e)}")
    
    def store_embeddings_in_db(self, db: Session) -> None:
        """Generate and store embeddings in PostgreSQL with pgvector"""
        if self.data is None or self.current_file_id is None:
            raise ValueError("No data loaded or file_id not set")
        
        try:
            print("🔄 Generating and storing embeddings in PostgreSQL...")
            
            for idx, row in self.data.iterrows():
                row_text = self._row_to_text(row)
                
                # Get or create embedding
                embedding = self.get_embedding(row_text)
                
                # Update the database record with embedding
                db_record = db.query(SteelFuturesData).filter(
                    SteelFuturesData.file_id == self.current_file_id,
                    SteelFuturesData.date == row['Date']
                ).first()
                
                if db_record:
                    db_record.embedding = embedding
                    db_record.content_text = row_text
                else:
                    # Create new record if not exists
                    db_record = SteelFuturesData(
                        file_id=self.current_file_id,
                        date=row['Date'],
                        price=row['Price'],
                        open_price=row['Open'],
                        high=row['High'],
                        low=row['Low'],
                        volume=row.get('Vol.', ''),
                        change_percent=row['Change %'],
                        content_text=row_text,
                        embedding=embedding
                    )
                    db.add(db_record)
            
            db.commit()
            print(f"✅ Stored {len(self.data)} embeddings in PostgreSQL with pgvector")
            
        except Exception as e:
            db.rollback()
            raise ValueError(f"Error storing embeddings: {str(e)}")
    
    def _preprocess_data(self) -> None:
        """Pre-process data for better analysis"""
        if self.data is not None:
            # Convert price columns to numeric (handling comma separators)
            price_columns = ['Price', 'Open', 'High', 'Low']
            for col in price_columns:
                if col in self.data.columns:
                    self.data[col] = pd.to_numeric(
                        self.data[col].astype(str).str.replace(',', ''), 
                        errors='coerce'
                    )
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using mxbai-embed-large"""
        if not text or not text.strip():
            return [0.0] * 1024  # Return zero vector for empty text
        
        cache_key = text.strip().lower()
        
        if cache_key in self.embeddings_cache:
            return self.embeddings_cache[cache_key]
        
        try:
            response = ollama.embeddings(model=self.embed_model, prompt=text)
            embedding = response['embedding']
            self.embeddings_cache[cache_key] = embedding
            return embedding
        except Exception as e:
            print(f"Error getting embedding for text: {e}")
            return [0.0] * 1024  # Return zero vector as fallback
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        if not vec1 or not vec2:
            return 0.0
            
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def _row_to_text(self, row) -> str:
        """Convert a dataframe row to descriptive text"""
        try:
            return (
                f"Date: {row['Date']}, Price: {row['Price']}, "
                f"Open: {row['Open']}, High: {row['High']}, Low: {row['Low']}, "
                f"Volume: {row.get('Vol.', 'N/A')}, Change %: {row['Change %']}"
            )
        except Exception as e:
            print(f"Error converting row to text: {e}")
            return str(row.to_dict())
    
    def find_relevant_context(self, query: str, top_k: int = 5, use_vector_search: bool = True) -> str:
        """Find most relevant context from steel data"""
        if self.data is None:
            return "No data available. Please load data first."
        
        if top_k <= 0:
            top_k = 5
            
        if use_vector_search and self.current_file_id:
            # We'll use vector search when available, fallback to local search
            try:
                from database.database import SessionLocal
                db = SessionLocal()
                context = self.find_relevant_context_vector_search(db, query, top_k)
                db.close()
                return context
            except Exception as e:
                print(f"Vector search failed, falling back to local search: {e}")
        
        # Fallback to local similarity search
        return self._find_relevant_context_local(query, top_k)
    
    def _find_relevant_context_local(self, query: str, top_k: int = 5) -> str:
        """Fallback local similarity search"""
        query_embedding = self.get_embedding(query)
        
        # Calculate similarities for each row
        similarities = []
        for idx, row in self.data.iterrows():
            row_text = self._row_to_text(row)
            row_embedding = self.get_embedding(row_text)
            similarity = self._cosine_similarity(query_embedding, row_embedding)
            similarities.append((similarity, row_text, idx))
        
        # Get top k most similar rows
        similarities.sort(key=lambda x: x[0], reverse=True)
        top_contexts = [context for _, context, _ in similarities[:top_k]]
        
        return "\n\n".join(top_contexts)
    
    def find_relevant_context_vector_search(self, db: Session, query: str, top_k: int = 5) -> str:
        """Find relevant context using PostgreSQL vector search with pgvector"""
        if self.current_file_id is None:
            raise ValueError("No file loaded for vector search")
        
        try:
            # Get query embedding
            query_embedding = self.get_embedding(query)
            
            # Convert to PostgreSQL vector format
            embedding_array = "[" + ",".join(map(str, query_embedding)) + "]"
            
            # Perform vector similarity search using cosine distance
            sql = text("""
                SELECT content_text, 
                       embedding <=> (:embedding)::vector as distance
                FROM steel_futures_data 
                WHERE file_id = :file_id 
                AND embedding IS NOT NULL
                ORDER BY distance ASC
                LIMIT :top_k
            """)
            
            result = db.execute(sql, {
                "embedding": embedding_array,
                "file_id": self.current_file_id,
                "top_k": top_k
            })
            
            top_contexts = [row[0] for row in result]
            
            if not top_contexts:
                return "No relevant context found using vector search."
            
            print(f"✅ Found {len(top_contexts)} relevant contexts using PostgreSQL vector search")
            return "\n\n".join(top_contexts)
            
        except Exception as e:
            print(f"Vector search error: {e}")
            raise
    
    def query(self, question: str, **kwargs) -> Dict[str, Any]:
        """Query the steel futures data with a question (non-streaming)"""
        if self.data is None:
            return {
                "success": False,
                "answer": "No data loaded. Please load data first.",
                "context_used": ""
            }
        
        top_k = kwargs.get('top_k', 5)
        temperature = kwargs.get('temperature', 0.1)
        use_vector_search = kwargs.get('use_vector_search', True)
        
        context = self.find_relevant_context(question, top_k=top_k, use_vector_search=use_vector_search)
        
        prompt = f"""Based on the following steel futures data, please answer the question:

CONTEXT DATA:
{context}

QUESTION: {question}

Please provide a detailed, accurate answer based strictly on the data provided. 
Focus on numerical trends, specific dates, price movements, and percentage changes.
If the exact answer cannot be determined from the context, please state what information is available."""

        try:
            response = ollama.generate(
                model=self.llm_model,
                prompt=prompt,
                options={
                    'temperature': temperature,
                    'top_k': 40,
                    'top_p': 0.9,
                    'num_ctx': 4096
                }
            )
            
            return {
                "success": True,
                "answer": response['response'],
                "context_used": context,
                "model_used": self.llm_model,
                "embedding_model_used": self.embed_model,
                "context_rows_used": top_k,
                "file_id": self.current_file_id,
                "used_vector_search": use_vector_search
            }
            
        except Exception as e:
            return {
                "success": False,
                "answer": f"Error generating response: {str(e)}",
                "context_used": context,
                "error": str(e)
            }
    
    def query_stream(self, question: str, **kwargs) -> Generator[Dict[str, Any], None, None]:
        """Stream the response for steel futures data queries"""
        if self.data is None:
            yield {"type": "error", "message": "No data loaded"}
            return
        
        top_k = kwargs.get('top_k', 5)
        temperature = kwargs.get('temperature', 0.1)
        use_vector_search = kwargs.get('use_vector_search', True)
        
        # First get context
        context = self.find_relevant_context(question, top_k=top_k, use_vector_search=use_vector_search)
        
        yield {
            "type": "context", 
            "message": f"Retrieved {top_k} relevant data points",
            "context_rows": top_k,
            "file_id": self.current_file_id,
            "used_vector_search": use_vector_search
        }
        
        prompt = f"""Based on the following steel futures data, please answer the question:

CONTEXT DATA:
{context}

QUESTION: {question}

Please provide a detailed, accurate answer based strictly on the data provided. 
Focus on numerical trends, specific dates, price movements, and percentage changes.
If the exact answer cannot be determined from the context, please state what information is available."""

        try:
            # Stream the response
            stream = ollama.generate(
                model=self.llm_model,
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
            
            for chunk in stream:
                if 'response' in chunk:
                    token = chunk['response']
                    full_response += token
                    yield {
                        "type": "token",
                        "token": token,
                        "partial": full_response
                    }
            
            yield {
                "type": "complete",
                "full_response": full_response,
                "model_used": self.llm_model,
                "file_id": self.current_file_id
            }
            
        except Exception as e:
            yield {
                "type": "error",
                "error": str(e)
            }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the models and data"""
        data_info = {}
        if self.data is not None:
            data_info = {
                "rows": len(self.data),
                "columns": list(self.data.columns),
                "date_range": {
                    "start": self.data['Date'].iloc[-1] if len(self.data) > 0 else "N/A",
                    "end": self.data['Date'].iloc[0] if len(self.data) > 0 else "N/A"
                },
                "cached_embeddings": len(self.embeddings_cache),
                "current_file_id": self.current_file_id
            }
        
        return {
            "embedding_model": self.embed_model,
            "llm_model": self.llm_model,
            "data_loaded": self.data is not None,
            "data_info": data_info
        }
    
    def clear_cache(self) -> None:
        """Clear cached embeddings"""
        self.embeddings_cache.clear()
        print("✓ Cleared embedding cache")
    
    def get_current_file_id(self) -> int:
        """Get the current file ID being used"""
        return self.current_file_id