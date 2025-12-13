"""
=================== ARAG CLI =================
Command-line interface for ARAG system
"""
import asyncio
import sys
from pathlib import Path
from src.data.seed_data import generate_items, get_all_test_users
from src.data.vector_store import vector_store
from src.pipeline.arag_pipeline import ARAGPipeline
from src.core.logger import logger
from src.core.llm_client import llm_client
from tests.test_pipeline import test_user, test_all_users


async def seed_vector_store():
    """Seed FAISS vector store with items"""
    print("Generating synthetic items...")
    items = generate_items(count=800)
    print(f"Generated {len(items)} items")
    
    print("\nGenerating embeddings and adding to vector store...")
    print("This may take a few minutes...")
    
    # Add items in batches to avoid memory issues
    batch_size = 100
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        await vector_store.add_items(batch)
        print(f"Added batch {i//batch_size + 1}/{(len(items) + batch_size - 1)//batch_size}")
    
    print("\nSaving vector store...")
    vector_store.save()
    
    print(f"\n✓ Vector store seeded with {vector_store.size()} items")
    print(f"  Index saved to: {vector_store.index_path}")
    print(f"  Metadata saved to: {vector_store.metadata_path}")


async def test_single_user(user_id: str):
    """Test pipeline for a single user"""
    await test_user(user_id)


async def test_all():
    """Test pipeline for all users"""
    await test_all_users()


async def interactive_mode():
    """Interactive mode for custom user input"""
    print("\n" + "="*60)
    print("ARAG Interactive Mode")
    print("="*60 + "\n")
    
    # Check if vector store exists
    if not vector_store.load():
        print("Vector store not found. Please run 'python main.py seed' first.")
        return
    
    print("Enter user interaction history (item IDs, one per line).")
    print("Format: item_id interaction_type (purchase/view/cart)")
    print("Example: item_0001 purchase")
    print("Press Enter twice when done.\n")
    
    from src.data.models import User, Interaction
    from datetime import datetime, timedelta
    
    user_id = input("User ID: ").strip() or "interactive_user_001"
    user = User(id=user_id)
    
    print("\nEnter interactions (item_id interaction_type):")
    lines = []
    while True:
        line = input()
        if not line:
            if lines:
                break
            continue
        lines.append(line)
    
    # Parse interactions
    base_date = datetime.now() - timedelta(days=180)
    for i, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) >= 2:
            item_id = parts[0]
            interaction_type = parts[1] if parts[1] in ["purchase", "view", "cart"] else "view"
            
            interaction = Interaction(
                item_id=item_id,
                timestamp=base_date + timedelta(days=i),
                interaction_type=interaction_type,
            )
            user.long_term_history.append(interaction)
    
    # Add session history (last 10 as session)
    if len(user.long_term_history) > 10:
        user.session_history = user.long_term_history[-10:]
        user.long_term_history = user.long_term_history[:-10]
    else:
        user.session_history = user.long_term_history
        user.long_term_history = []
    
    print(f"\nUser: {user.id}")
    print(f"Long-term history: {len(user.long_term_history)} interactions")
    print(f"Session history: {len(user.session_history)} interactions")
    print("\nRunning pipeline...\n")
    
    pipeline = ARAGPipeline()
    recommendations = await pipeline.run(user)
    
    print(f"\n{'='*60}")
    print("Recommendations:")
    print(f"{'='*60}\n")
    
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec.item.title if rec.item else rec.item_id}")
        print(f"   {rec.explanation}")
        if rec.item:
            print(f"   Price: ${rec.item.price:.2f}")
        print()
    
    cost = llm_client.get_cost_summary()
    print(f"\nCost: ${cost['total_cost']:.4f}")
    print(f"Tokens: {cost['total_tokens']:,}")


def main():
    """Main CLI entry point"""
    if len(sys.argv) < 2:
        print("ARAG - Agentic Retrieval Augmented Generation")
        print("\nUsage:")
        print("  python main.py seed              - Seed vector store with items")
        print("  python main.py test --all       - Test all predefined users")
        print("  python main.py test --user <id>  - Test single user")
        print("  python main.py interactive      - Interactive mode")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "seed":
        asyncio.run(seed_vector_store())
    
    elif command == "test":
        if len(sys.argv) > 2 and sys.argv[2] == "--all":
            asyncio.run(test_all())
        elif len(sys.argv) > 3 and sys.argv[2] == "--user":
            user_id = sys.argv[3]
            asyncio.run(test_single_user(user_id))
        else:
            print("Usage: python main.py test --all | python main.py test --user <user_id>")
            sys.exit(1)
    
    elif command == "interactive":
        asyncio.run(interactive_mode())
    
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()

