# ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation

Independent implementation of [ARAG by Yousefi Maragheh et al. (2025)](https://arxiv.org/abs/2506.21931). The included CLI exercises a synthetic catalog and test users. The original paper reports benchmark results on its own datasets.

## Overview

ARAG is a multi-agent recommendation system that uses 4 specialized LLM agents to understand user intent and generate personalized recommendations. Unlike traditional RAG systems that rely on simple embedding similarity, ARAG uses agentic reasoning to:

1. **Understand user preferences** from long-term and session history
2. **Evaluate semantic alignment** between items and user intent using Natural Language Inference
3. **Summarize contextual patterns** in aligned items
4. **Rank recommendations** considering relevance, diversity, and user preferences

## Architecture

```
User History → RAG Retrieval → User Understanding Agent → NLI Agent → Context Summary Agent → Item Ranker Agent → Recommendations
```

### Components

- **RAG Retriever**: Initial candidate retrieval using FAISS vector similarity (200 candidates)
- **User Understanding Agent**: Summarizes user preferences, budget, and current intent
- **NLI Agent**: Evaluates semantic alignment for each candidate (parallel processing)
- **Context Summary Agent**: Condenses NLI findings into focused context
- **Item Ranker Agent**: Generates final ranked list with explanations

## Setup

### Prerequisites

- Python 3.10+
- UV package manager
- OpenAI API key

### Installation

1. Clone the repository:
```bash
git clone https://github.com/mahdi-eth/ARAG-RecSys.git
cd ARAG-RecSys
```

2. Install dependencies with UV:
```bash
uv sync --no-install-project
```

3. Create a local `.env` file containing `OPENAI_API_KEY=<your key>` or export the variable in your shell.

4. Seed the vector store:
```bash
uv run --no-install-project python main.py seed
```

This generates 800 synthetic e-commerce items and creates embeddings. The process takes a few minutes.

## Usage

### Test with Predefined Users

Test all predefined users:
```bash
uv run --no-install-project python main.py test --all
```

Test a specific user:
```bash
uv run --no-install-project python main.py test --user tech_enthusiast_001
```

Available test users:
- `tech_enthusiast_001` - Gaming/tech focus, high budget
- `minimalist_001` - Simple, eco-friendly, mid budget
- `fitness_focus_001` - Workout equipment, varied budget
- `home_decorator_001` - Furniture/decor, style-conscious

### Interactive Mode

Create custom user interactions:
```bash
uv run --no-install-project python main.py interactive
```

Enter item IDs and interaction types (purchase/view/cart) to test with custom data.

## Configuration

Edit `config/config.yaml` to customize:

- **LLM settings**: Model, temperature, max tokens
- **Retrieval**: Top K for initial retrieval, final K for recommendations
- **Agents**: Parallel workers for NLI agent, caching, score thresholds
- **Logging**: Log level, console output, log directory

## Logging

ARAG logs all agent outputs to JSON files in `logs/`. Each log entry includes:

- Agent name and timestamp
- Input/output data
- Explanation text returned by the agents
- Token usage and latency
- Performance metrics

Logs are also printed to console with agent outputs prominently displayed.

## Project Structure

```
ARAG/
├── src/
│   ├── core/           # Configuration, logging, LLM client
│   ├── data/           # Models, seed data, vector store
│   ├── agents/         # 4 specialized agents
│   ├── retrieval/      # RAG retriever
│   ├── pipeline/       # Main orchestration
│   └── utils/          # Metrics and utilities
├── tests/              # Test users and test scripts
├── config/             # Configuration files
├── logs/               # Agent reasoning logs
└── data/               # FAISS index and metadata
```

## How It Works

### 1. RAG Retrieval
User's interaction history is embedded and used to search FAISS for similar items. Returns top 200 candidates.

### 2. User Understanding Agent
Analyzes user's long-term history (6 months) and recent session (last 10 interactions) to summarize:
- Key preferences
- Budget range
- Current shopping intent
- Style preferences

### 3. NLI Agent
For each candidate item, evaluates semantic alignment with user intent:
- **Strong alignment**: Item strongly supports user intent
- **Moderate alignment**: Item partially supports intent
- **Weak alignment**: Item is neutral or contradicts intent

Processes candidates in parallel (configurable, default 10 workers).

### 4. Context Summary Agent
Analyzes top-scoring candidates (filtered by NLI threshold) and summarizes:
- Common patterns across aligned items
- Key attributes that make items relevant
- Value propositions for the user

### 5. Item Ranker Agent
Ranks final candidates considering:
- Relevance to user intent
- Diversity (avoids too similar items)
- Value proposition
- User preferences and budget

Returns top K recommendations with explanations.

## Performance

The system tracks:
- **Latency**: Per-agent and total pipeline latency
- **Cost**: Token usage and API costs per run
- **Metrics**: NDCG@K and Hit@K (if ground truth available)

## Evaluation

Use `src/utils/metrics.py` for evaluation:
- `ndcg_at_k()`: Normalized Discounted Cumulative Gain
- `hit_at_k()`: Hit rate at K

## Key Design Decisions

1. **FAISS over cloud services**: Local, fast, no API costs for retrieval
2. **Structured logging**: JSON logs enable analysis and debugging
3. **Async NLI processing**: Parallel candidate evaluation reduces latency
4. **Caching**: User Understanding Agent caches results per user session
5. **Error handling**: Graceful degradation if agents fail
6. **Modular agents**: Each agent is independently testable

## Limitations

- Synthetic data: Uses generated items/users for demonstration
- No real-time updates: Vector store must be re-seeded to add new items
- Cost: LLM calls can be expensive for large candidate sets
- Ground truth: Test users don't have labeled relevant items for metrics

## Future Improvements

- Real dataset integration (Amazon, MovieLens, etc.)
- Incremental vector store updates
- Prompt optimization and A/B testing
- Multi-modal support (images, reviews)
- User feedback loop for learning

## Attribution

Reza Yousefi Maragheh et al. (2025). [ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation](https://arxiv.org/abs/2506.21931).
