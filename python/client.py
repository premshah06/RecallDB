from sentence_transformers import SentenceTransformer
import aimemory  # This is the compiled C++ module
from typing import List, Dict, Optional
import numpy as np

class AIMemoryClient:
    """
    High-level client for AI Memory Store with automatic embedding generation.
    """
    
    def __init__(
        self,
        dimension: int = 384,
        index_type: str = "hnsw",
        model_name: str = "all-MiniLM-L6-v2"
    ):
        # Initialize embedding model
        # Note: If dimension is provided but doesn't match model, model dimension takes precedence
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        # Initialize C++ backend
        idx_type = getattr(aimemory.IndexType, index_type.upper())
        self.store = aimemory.MemoryStore(self.dimension, idx_type)
    
    def add(
        self,
        content: str,
        metadata: Optional[Dict[str, str]] = None
    ) -> str:
        """Add a memory with automatic embedding generation."""
        embedding = self.model.encode(content).tolist()
        return self.store.add(embedding, content, metadata or {})
    
    def add_batch(
        self,
        contents: List[str],
        metadata_list: Optional[List[Dict[str, str]]] = None
    ) -> List[str]:
        """Add multiple memories efficiently."""
        embeddings = self.model.encode(contents)
        metadata_list = metadata_list or [{}] * len(contents)
        
        ids = []
        for emb, content, meta in zip(embeddings, contents, metadata_list):
            ids.append(self.store.add(emb.tolist(), content, meta))
        return ids
    
    def search(
        self,
        query: str,
        k: int = 10,
        threshold: float = 0.0,
        filter: Optional[Dict[str, str]] = None
    ) -> List[dict]:
        """Search for similar memories."""
        query_embedding = self.model.encode(query).tolist()
        results = self.store.search(query_embedding, k, threshold, filter or {})
        
        return [
            {
                "id": r.id,
                "content": r.content,
                "score": r.score,
                "metadata": dict(r.metadata)
            }
            for r in results
        ]
    
    def remember(self, content: str, **metadata) -> str:
        """Semantic alias for add()."""
        return self.add(content, metadata)
    
    def recall(self, query: str, k: int = 5) -> List[dict]:
        """Semantic alias for search()."""
        return self.search(query, k)
    
    def save(self, path: str):
        """Persist memory store to disk."""
        self.store.save(path)
    
    def load(self, path: str):
        """Load memory store from disk."""
        self.store.load(path)

    def __len__(self):
        return len(self.store)
