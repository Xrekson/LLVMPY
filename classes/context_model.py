from abc import ABC, abstractmethod
from typing import List, Dict, Any, Generator
import pandas as pd
from sqlalchemy.orm import Session

class ContextModel(ABC):
    """Interface for context-based question answering models with PostgreSQL and pgvector support"""
    
    @abstractmethod
    def load_data(self, data: pd.DataFrame, file_id: int = None) -> None:
        """Load and prepare data for querying"""
        pass
    
    @abstractmethod
    def load_from_database(self, db: Session, file_id: int = None) -> None:
        """Load data from database"""
        pass
    
    @abstractmethod
    def store_embeddings_in_db(self, db: Session) -> None:
        """Store embeddings in PostgreSQL with pgvector"""
        pass
    
    @abstractmethod
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for given text"""
        pass
    
    @abstractmethod
    def find_relevant_context(self, query: str, top_k: int = 5, use_vector_search: bool = True) -> str:
        """Find most relevant context using vector search"""
        pass
    
    @abstractmethod
    def find_relevant_context_vector_search(self, db: Session, query: str, top_k: int = 5) -> str:
        """Find relevant context using PostgreSQL vector search"""
        pass
    
    @abstractmethod
    def query(self, question: str, **kwargs) -> Dict[str, Any]:
        """Query the model with a question (non-streaming)"""
        pass
    
    @abstractmethod
    def query_stream(self, question: str, **kwargs) -> Generator[Dict[str, Any], None, None]:
        """Stream the response for queries"""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the models being used"""
        pass
    
    @abstractmethod
    def clear_cache(self) -> None:
        """Clear any cached embeddings or data"""
        pass
    
    @abstractmethod
    def get_current_file_id(self) -> int:
        """Get the current file ID being used"""
        pass