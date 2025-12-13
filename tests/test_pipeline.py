"""
=================== Pipeline Test Script =================
Test ARAG pipeline with predefined users
"""
import asyncio
from src.pipeline.arag_pipeline import ARAGPipeline
from src.data.seed_data import get_all_test_users
from src.core.logger import logger
from src.core.llm_client import llm_client


async def test_user(user_id: str):
    """Test pipeline for a single user"""
    from tests.test_users import get_test_user_by_id
    
    user = get_test_user_by_id(user_id)
    if not user:
        print(f"User not found: {user_id}")
        return
    
    print(f"\n{'='*60}")
    print(f"Testing user: {user.id}")
    print(f"Long-term history: {len(user.long_term_history)} interactions")
    print(f"Session history: {len(user.session_history)} interactions")
    print(f"{'='*60}\n")
    
    pipeline = ARAGPipeline()
    
    try:
        recommendations = await pipeline.run(user)
        
        print(f"\n{'='*60}")
        print(f"Recommendations for {user.id}:")
        print(f"{'='*60}\n")
        
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec.item.title if rec.item else rec.item_id}")
            print(f"   Score: {rec.relevance_score:.3f}")
            print(f"   Explanation: {rec.explanation}")
            if rec.item:
                print(f"   Price: ${rec.item.price:.2f}")
            print()
        
        # Cost summary
        cost = llm_client.get_cost_summary()
        print(f"\nCost: ${cost['total_cost']:.4f}")
        print(f"Tokens: {cost['total_tokens']:,}")
        print(f"{'='*60}\n")
    
    except Exception as e:
        print(f"Error testing user {user_id}: {e}")
        import traceback
        traceback.print_exc()


async def test_all_users():
    """Test pipeline for all predefined users"""
    users = get_all_test_users()
    
    print(f"\n{'='*60}")
    print(f"Testing {len(users)} users")
    print(f"{'='*60}\n")
    
    pipeline = ARAGPipeline()
    total_cost = 0.0
    total_tokens = 0
    
    for user in users:
        print(f"\n{'='*80}")
        print(f"User: {user.id}")
        print(f"{'='*80}\n")
        
        try:
            # Reset cost tracking per user
            llm_client.reset_cost_tracking()
            
            recommendations = await pipeline.run(user)
            
            print(f"\nTop 5 Recommendations:")
            for i, rec in enumerate(recommendations[:5], 1):
                print(f"  {i}. {rec.item.title if rec.item else rec.item_id}")
            
            cost = llm_client.get_cost_summary()
            total_cost += cost["total_cost"]
            total_tokens += cost["total_tokens"]
            
            print(f"\nCost for this user: ${cost['total_cost']:.4f}")
        
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print(f"Total Cost: ${total_cost:.4f}")
    print(f"Total Tokens: {total_tokens:,}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        user_id = sys.argv[1]
        asyncio.run(test_user(user_id))
    else:
        asyncio.run(test_all_users())

