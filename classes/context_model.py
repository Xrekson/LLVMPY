from abc import ABC, abstractmethod
from typing import List, Dict, Any, Generator
import pandas as pd

class ContextModel(ABC):
    """Interface for context-based question answering models with streaming support"""
    
    @abstractmethod
    def load_data(self, data: pd.DataFrame) -> None:
        """Load and prepare data for querying"""
        pass
    
    @abstractmethod
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for given text"""
        pass
    
    @abstractmethod
    def find_relevant_context(self, query: str, top_k: int = 5) -> str:
        """Find most relevant context for the query"""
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