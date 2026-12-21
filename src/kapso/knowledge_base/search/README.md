# Knowledge Search

Semantic search over wiki pages using embeddings (Weaviate), LLM reranking, and graph structure (Neo4j).

## Installation

### 1. Install Dependencies

```bash
pip install weaviate-client>=4.0.0 openai>=1.0.0 neo4j
```

Or install the full package:

```bash
pip install -e .
```

### 2. Start Services

**Weaviate** (vector database for embeddings):

```bash
docker run -d --name weaviate \
    -p 127.0.0.1:8081:8080 -p 127.0.0.1:50051:50051 \
    -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
    -e PERSISTENCE_DATA_PATH='/var/lib/weaviate' \
    semitechnologies/weaviate:latest
```

**Neo4j** (graph database for connections):

```bash
docker run -d --name neo4j \
    -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
    -e NEO4J_AUTH=neo4j/<your-password> \
    neo4j:latest
```

### 3. Set Environment Variables

```bash
# Embeddings: OpenAI by default (the SDK reads OPENAI_API_KEY) ...
export OPENAI_API_KEY="sk-..."
# ... or Google Vertex AI (embedding_provider: vertex), which uses
# Application Default Credentials:  gcloud auth application-default login

# The Neo4j password is the one connection secret. The endpoints are config:
# knowledge_search.params weaviate_url, weaviate_grpc_port, neo4j_uri, neo4j_user
# (defaults: http://localhost:8080, 50051, bolt://localhost:7687, neo4j).
export NEO4J_PASSWORD="<your-password>"
```

## Usage

### Index Wiki Pages (First Time)

```python
from kapso.knowledge.search import KnowledgeSearchFactory, KGIndexInput

# Create search backend
search = KnowledgeSearchFactory.create("kg_graph_search")

# Index from wiki directory
search.index(KGIndexInput(
    wiki_dir="data/wikis",
    persist_path="data/indexes/wikis.json",
))
```

### Search (Using Already Indexed Data)

Data persists in Weaviate and Neo4j. Just create and query:

```python
from kapso.knowledge.search import KnowledgeSearchFactory, KGSearchFilters, PageType

# Create search (connects to existing indexed data)
search = KnowledgeSearchFactory.create("kg_graph_search")

# Basic search
result = search.search("How to fine-tune LLM?")

# Search with filters
result = search.search(
    query="LoRA best practices",
    filters=KGSearchFilters(
        top_k=5,
        min_score=0.5,
        page_types=[PageType.HEURISTIC, PageType.WORKFLOW],
        domains=["LLMs"],
    ),
)

# Access results
for item in result:
    print(f"{item.id} ({item.page_type}) - Score: {item.score:.2f}")
    
    # Graph connections (from Neo4j)
    connected = item.metadata.get("connected_pages", [])
    print(f"  Connected to {len(connected)} pages")
```

## Search Pipeline

```
Query → Embedding → Weaviate Search → LLM Reranker → Graph Enrichment → Results
```

1. **Embedding**: Generate query embedding with the index's provider (OpenAI or Vertex AI)
2. **Weaviate Search**: Find top-2K similar pages by vector similarity
3. **LLM Reranker**: Use gpt-4.1-mini to rerank by relevance (optional)
4. **Graph Enrichment**: Add connected pages from Neo4j (optional)

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_llm_reranker` | `True` | Enable LLM-based result reranking |
| `reranker_model` | `gpt-4.1-mini` | Model for reranking |
| `include_connected_pages` | `True` | Include graph connections |
| `embedding_provider` | `openai` | `openai` or `vertex` (Google Vertex AI) |
| `embedding_model` | `text-embedding-3-large` | Embedding model of that provider, e.g. `gemini-embedding-2` for `vertex` |
| `vertex_project` | none | GCP project for `vertex` (required) |
| `vertex_location` | `global` | Vertex location serving the model |
| `embedding_dimensions` | model default | Output size (Matryoshka) |
| `weaviate_collection` | `KGWikiPages` | Weaviate collection name |

### Examples

```python
# Default: reranking + graph enrichment
search = KnowledgeSearchFactory.create("kg_graph_search")

# Fast: no reranking, no graph (semantic search only)
search = KnowledgeSearchFactory.create(
    "kg_graph_search",
    params={"use_llm_reranker": False, "include_connected_pages": False}
)

# Using preset
search = KnowledgeSearchFactory.create("kg_graph_search", preset="FAST")
```

## Directory Structure

```
src/knowledge/search/
├── base.py              # Abstract classes and data structures
├── factory.py           # Factory for creating search backends
├── embeddings.py        # Embedding providers: OpenAI (default) and Google Vertex AI
├── kg_graph_search.py   # Weaviate + Neo4j + LLM reranker (includes wiki parser)
├── kg_llm_navigation_search.py  # LLM navigation implementation
└── knowledge_search.yaml        # Configuration presets
```

## Presets (knowledge_search.yaml)

```yaml
kg_graph_search:
  presets:
    DEFAULT:        # Full pipeline
      params:
        use_llm_reranker: true
        include_connected_pages: true
    
    FAST:           # Semantic search only
      params:
        use_llm_reranker: false
        include_connected_pages: false
    
    RERANK_ONLY:    # Reranking without graph
      params:
        use_llm_reranker: true
        include_connected_pages: false
```

## Test

```bash
# Set environment variables (or source .env)
source .env
export NEO4J_PASSWORD="<your-password>"

# Run test
python tests/manual/test_search.py
```
