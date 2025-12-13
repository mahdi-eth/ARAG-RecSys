"""
=================== RAG Retriever =================
Initial candidate retrieval using embedding-based similarity
"""
from typing import List, Tuple
from src.data.models import User, Item
from src.data.vector_store import vector_store
from src.core.llm_client import llm_client
from src.core.config import config
from src.core.logger import logger


class RAGRetriever:
    """
    Retrieves initial candidate set using FAISS vector similarity
    Embeds user context and searches for similar items
    """
    
    def __init__(self):
        self.top_k = config.retrieval["top_k"]
    
    async def retrieve(self, user: User) -> List[Tuple[Item, float]]:
        """
        Retrieve candidate items for user
        
        Args:
            user: User with interaction history
        
        Returns:
            List of (Item, similarity_score) tuples
        """
        # Generate embedding for user context
        context_text = user.to_context_text()
        
        if not context_text:
            logger.log_pipeline_step(
                "rag_retrieval",
                "No user context available, returning empty results",
            )
            return []
        
        # Get embedding
        embedding_result = await llm_client.get_embedding(context_text)
        query_embedding = embedding_result["embedding"]
        
        # Search vector store
        results = vector_store.search(query_embedding, top_k=self.top_k)
        
        logger.log_pipeline_step(
            "rag_retrieval",
            f"Retrieved {len(results)} candidates from vector store",
            data={
                "top_k": self.top_k,
                "top_scores": [score for _, score in results[:5]],
            },
        )
        
        return results

