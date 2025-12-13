"""
=================== FAISS Vector Store =================
Local vector database for item embeddings
"""
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import faiss
from src.data.models import Item
from src.core.config import config
from src.core.llm_client import llm_client


class VectorStore:
    """
    FAISS-based vector store for item embeddings
    Supports save/load and similarity search
    """
    
    def __init__(self, dimension: int = 1536):
        self.dimension = dimension
        self.index: Optional[faiss.Index] = None
        self.item_metadata: Dict[str, Item] = {}
        self.id_to_index: Dict[str, int] = {}  # item_id -> FAISS index position
        self.index_to_id: Dict[int, str] = {}  # FAISS index position -> item_id
        
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)
        self.index_path = self.data_dir / "faiss_index.bin"
        self.metadata_path = self.data_dir / "item_metadata.json"
    
    def initialize(self) -> None:
        """Initialize empty FAISS index"""
        # L2 distance index (InnerProduct for cosine similarity)
        self.index = faiss.IndexFlatL2(self.dimension)
    
    async def add_items(self, items: List[Item]) -> None:
        """
        Add items to vector store with embeddings (async)
        
        Args:
            items: List of Item objects to add
        """
        if self.index is None:
            self.initialize()
        
        # Generate embeddings for all items (parallel)
        import asyncio
        texts = [item.to_text() for item in items]
        
        embedding_tasks = [llm_client.get_embedding(text) for text in texts]
        embedding_results = await asyncio.gather(*embedding_tasks)
        
        embeddings_list = [result["embedding"] for result in embedding_results]
        embeddings = np.array(embeddings_list, dtype=np.float32)
        
        # Add to FAISS index
        start_idx = self.index.ntotal
        self.index.add(embeddings)
        
        # Store metadata
        for i, item in enumerate(items):
            idx = start_idx + i
            self.item_metadata[item.id] = item
            self.id_to_index[item.id] = idx
            self.index_to_id[idx] = item.id
    
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
    ) -> List[Tuple[Item, float]]:
        """
        Search for similar items
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
        
        Returns:
            List of (Item, similarity_score) tuples
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Convert to numpy array
        query_vector = np.array([query_embedding], dtype=np.float32)
        
        # Search
        distances, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        
        # Convert distances to similarity scores (L2 distance -> similarity)
        # Lower distance = higher similarity
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            
            item_id = self.index_to_id.get(idx)
            if item_id:
                item = self.item_metadata[item_id]
                # Convert L2 distance to similarity (1 / (1 + distance))
                similarity = 1.0 / (1.0 + float(dist))
                results.append((item, similarity))
        
        return results
    
    def get_item(self, item_id: str) -> Optional[Item]:
        """Get item by ID"""
        return self.item_metadata.get(item_id)
    
    def save(self) -> None:
        """Save index and metadata to disk"""
        if self.index is None:
            return
        
        # Save FAISS index
        faiss.write_index(self.index, str(self.index_path))
        
        # Save metadata (convert Items to dicts for JSON)
        metadata_dict = {
            item_id: item.model_dump() for item_id, item in self.item_metadata.items()
        }
        
        with open(self.metadata_path, "w") as f:
            json.dump(metadata_dict, f, indent=2, default=str)
        
        # Save index mappings
        mapping_path = self.data_dir / "index_mappings.pkl"
        with open(mapping_path, "wb") as f:
            pickle.dump({
                "id_to_index": self.id_to_index,
                "index_to_id": self.index_to_id,
            }, f)
    
    def load(self) -> bool:
        """
        Load index and metadata from disk
        
        Returns:
            True if loaded successfully, False otherwise
        """
        if not self.index_path.exists() or not self.metadata_path.exists():
            return False
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(str(self.index_path))
            
            # Load metadata
            with open(self.metadata_path, "r") as f:
                metadata_dict = json.load(f)
            
            self.item_metadata = {
                item_id: Item(**data) for item_id, data in metadata_dict.items()
            }
            
            # Load index mappings
            mapping_path = self.data_dir / "index_mappings.pkl"
            if mapping_path.exists():
                with open(mapping_path, "rb") as f:
                    mappings = pickle.load(f)
                    self.id_to_index = mappings.get("id_to_index", {})
                    self.index_to_id = mappings.get("index_to_id", {})
            else:
                # Rebuild mappings if not found
                self._rebuild_mappings()
            
            return True
        
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return False
    
    def _rebuild_mappings(self) -> None:
        """Rebuild index mappings from metadata"""
        self.id_to_index = {}
        self.index_to_id = {}
        
        # This is approximate - we'd need to store the mapping properly
        # For now, we'll search to find items (not ideal but works)
        pass
    
    def size(self) -> int:
        """Get number of items in store"""
        return len(self.item_metadata) if self.index else 0


# Global vector store instance
vector_store = VectorStore()

