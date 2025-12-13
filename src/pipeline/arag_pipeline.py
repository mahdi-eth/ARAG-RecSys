"""
=================== ARAG Pipeline =================
Main orchestration of all agents in sequence
"""
import time
from typing import List
from src.data.models import User, RankedItem
from src.retrieval.rag_retriever import RAGRetriever
from src.agents.user_understanding import UserUnderstandingAgent
from src.agents.nli_agent import NLIAgent
from src.agents.context_summary import ContextSummaryAgent
from src.agents.item_ranker import ItemRankerAgent
from src.core.config import config
from src.core.logger import logger
from src.core.llm_client import llm_client


class ARAGPipeline:
    """
    Main ARAG pipeline orchestrating all agents
    """
    
    def __init__(self):
        self.retriever = RAGRetriever()
        self.user_agent = UserUnderstandingAgent()
        self.nli_agent = NLIAgent()
        self.context_agent = ContextSummaryAgent()
        self.ranker_agent = ItemRankerAgent()
        
        self.top_k = config.retrieval["top_k"]
        self.final_k = config.retrieval["final_k"]
        self.nli_threshold = config.agents.get("nli_score_threshold", 0.5)
    
    async def run(self, user: User) -> List[RankedItem]:
        """
        Run complete ARAG pipeline for user
        
        Args:
            user: User with interaction history
        
        Returns:
            List of ranked recommendations
        """
        start_time = time.time()
        
        logger.log_pipeline_step(
            "pipeline_start",
            f"Starting ARAG pipeline for user: {user.id}",
            data={
                "long_term_history": len(user.long_term_history),
                "session_history": len(user.session_history),
            },
        )
        
        try:
            # Step 1: RAG Retrieval
            candidates_with_scores = await self.retriever.retrieve(user)
            candidates = [item for item, _ in candidates_with_scores]
            
            if not candidates:
                logger.log_pipeline_step(
                    "pipeline_error",
                    "No candidates retrieved, returning empty results",
                )
                return []
            
            # Step 2: User Understanding Agent
            user_intent = await self.user_agent.process(user)
            
            # Step 3: NLI Agent (parallel processing)
            scored_candidates = await self.nli_agent.process(user_intent, candidates)
            
            # Step 4: Filter by NLI score threshold
            filtered_candidates = [
                c for c in scored_candidates
                if c.get("score", 0.0) >= self.nli_threshold
            ]
            
            logger.log_pipeline_step(
                "nli_filtering",
                f"Filtered {len(filtered_candidates)}/{len(scored_candidates)} candidates above threshold {self.nli_threshold}",
            )
            
            if not filtered_candidates:
                logger.log_pipeline_step(
                    "pipeline_warning",
                    "No candidates passed NLI threshold, using top scores",
                )
                # Fallback: use top candidates by score
                filtered_candidates = sorted(
                    scored_candidates,
                    key=lambda x: x.get("score", 0.0),
                    reverse=True,
                )[:50]
            
            # Step 5: Context Summary Agent
            context_summary = await self.context_agent.process(
                filtered_candidates,
                top_n=50,
            )
            
            # Step 6: Item Ranker Agent
            ranked_items = await self.ranker_agent.process(
                context_summary,
                filtered_candidates,
                top_k=self.final_k,
            )
            
            # Log completion
            total_latency = (time.time() - start_time) * 1000
            cost_summary = llm_client.get_cost_summary()
            
            logger.log_pipeline_step(
                "pipeline_complete",
                f"Pipeline completed successfully",
                data={
                    "total_latency_ms": total_latency,
                    "candidates_retrieved": len(candidates),
                    "candidates_scored": len(scored_candidates),
                    "candidates_filtered": len(filtered_candidates),
                    "final_recommendations": len(ranked_items),
                    "total_cost": cost_summary["total_cost"],
                    "total_tokens": cost_summary["total_tokens"],
                },
            )
            
            return ranked_items
        
        except Exception as e:
            logger.log_pipeline_step(
                "pipeline_error",
                f"Pipeline failed: {str(e)}",
                data={"error_type": type(e).__name__},
            )
            raise

