"""
=================== Evaluation Metrics =================
NDCG@K and Hit@K calculations for recommendation evaluation
"""
from typing import List


def ndcg_at_k(
    recommended: List[str],
    relevant: List[str],
    k: int,
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at K
    
    Args:
        recommended: List of recommended item IDs (in order)
        relevant: List of relevant item IDs (ground truth)
        k: Cutoff for evaluation
    
    Returns:
        NDCG@K score (0.0 to 1.0)
    """
    if k == 0 or not relevant:
        return 0.0
    
    # Create set for O(1) lookup
    relevant_set = set(relevant)
    
    # Calculate DCG@K
    dcg = 0.0
    for i, item_id in enumerate(recommended[:k], 1):
        if item_id in relevant_set:
            # Relevance = 1 if relevant, 0 otherwise
            rel = 1.0
            dcg += rel / __log2(i + 1)
    
    # Calculate IDCG@K (ideal DCG - all relevant items at top)
    idcg = 0.0
    num_relevant = min(k, len(relevant))
    for i in range(1, num_relevant + 1):
        idcg += 1.0 / __log2(i + 1)
    
    # NDCG = DCG / IDCG
    if idcg == 0.0:
        return 0.0
    
    return dcg / idcg


def hit_at_k(
    recommended: List[str],
    relevant: List[str],
    k: int,
) -> float:
    """
    Calculate Hit Rate at K
    
    Args:
        recommended: List of recommended item IDs
        relevant: List of relevant item IDs (ground truth)
        k: Cutoff for evaluation
    
    Returns:
        Hit@K score (0.0 or 1.0)
    """
    if k == 0 or not relevant:
        return 0.0
    
    relevant_set = set(relevant)
    recommended_top_k = recommended[:k]
    
    # Check if any recommended item is relevant
    for item_id in recommended_top_k:
        if item_id in relevant_set:
            return 1.0
    
    return 0.0


def __log2(x: float) -> float:
    """Calculate log base 2"""
    import math
    return math.log2(x) if x > 0 else 1.0

