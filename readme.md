# Constructing Intelligent Knowledge Graphs: A Local Development Guide

## Overview

This implementation demonstrates the construction of a semantic knowledge network using modern natural language processing and graph database technologies. The system processes unstructured documents to extract meaningful relationships and entities, organizing them in a queryable graph structure powered by Neo4j.

## Technical Architecture

### Core Components

- **Graph Database**: Neo4j for persistent graph storage and traversal
- **Document Processing**: LlamaIndex framework for document ingestion and analysis
- **Semantic Embeddings**: Hugging Face models for text vectorization
- **Language Model**: Ollama-hosted LLM for entity extraction and reasoning

## Installation & Configuration

### Prerequisites

```bash
# Install Python dependencies
pip install llama-index-core neo4j llama-index-graph-stores-neo4j
pip install llama-index-embeddings-huggingface einops

# Verify Ollama installation
ollama run llama3.2:1b
```

### Database Infrastructure

```bash
# Deploy Neo4j with Docker
docker run -p 7474:7474 -p 7687:7687 \
  -v $PWD/data:/data \
  -v $PWD/plugins:/plugins \
  --name neo4j-apoc \
  -e NEO4J_apoc_export_file_enabled=true \
  -e NEO4J_apoc_import_file_enabled=true \
  -e NEO4J_apoc_import_file_use__neo4j__config=true \
  -e NEO4J_PLUGINS='["apoc"]' \
  neo4j:latest
```

## Implementation Guide

### 1. Model Initialization

```python
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# Configure embedding model
embed_model = HuggingFaceEmbedding(
    model_name="nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
    cache_folder='./hf_cache'
)

# Initialize language model
llm = Ollama(
    model="llama3.2:1b",
    base_url="http://localhost:11434",
    request_timeout=8000
)
```

### 2. Database Connectivity

```python
import os
from neo4j import GraphDatabase
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore

# Connection parameters
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "tango-uncle-flag-loyal-fantasy-7396")

# Validate connection
def verify_neo4j_connection():
    try:
        with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD)) as driver:
            with driver.session() as session:
                result = session.run("RETURN 'Connection established successfully'")
                print(result.single()[0])
    except Exception as e:
        print(f"Connection error: {e}")

verify_neo4j_connection()

# Initialize graph store interface
graph_store = Neo4jPropertyGraphStore(
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    url=NEO4J_URI,
)
```

### 3. Document Processing Pipeline

```python
from llama_index.core import SimpleDirectoryReader

# Load source documents
document_loader = SimpleDirectoryReader("./dataF/")
raw_documents = document_loader.load_data()
```

### 4. Knowledge Graph Construction

```python
from llama_index.core import PropertyGraphIndex
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor
import nest_asyncio
nest_asyncio.apply()

# Configure entity relationship extractor
relationship_extractor = SimpleLLMPathExtractor(llm=llm)

# Build graph index from documents
knowledge_index = PropertyGraphIndex.from_documents(
    raw_documents,
    embed_model=embed_model,
    kg_extractors=[relationship_extractor],
    property_graph_store=graph_store,
    show_progress=True,
)
```

### 5. Information Retrieval System

```python
from llama_index.core import Settings
from llama_index.core.indices.property_graph import LLMSynonymRetriever, VectorContextRetriever

# Configure global settings
Settings.llm = llm
Settings.embed_model = embed_model

# Initialize multi-strategy retrieval
semantic_retriever = LLMSynonymRetriever(
    knowledge_index.property_graph_store,
    llm=llm,
    include_text=False
)
vector_retriever = VectorContextRetriever(
    knowledge_index.property_graph_store,
    embed_model=embed_model,
    include_text=False
)

# Create unified retrieval interface
composite_retriever = knowledge_index.as_retriever(
    sub_retrievers=[semantic_retriever, vector_retriever]
)

# Execute knowledge query
query_context = composite_retriever.retrieve("Who is Paul Graham?")
for knowledge_segment in query_context:
    print(knowledge_segment.text)
```

### 6. Interactive Query Interface

```python
# Initialize question-answering engine
qa_engine = knowledge_index.as_query_engine(include_text=True)

# Execute natural language query
response = qa_engine.query("Who is Paul Graham?")
print(response.response)
```

## Expected Knowledge Extraction

The system successfully identifies and structures information about entities:

- **Paul Graham**: American entrepreneur, writer, and programmer
- **Professional History**: Viaweb co-founder, Lisp contributor, Y Combinator founder
- **Relationships**: Connects to relevant organizations and technological contributions

## Operational Notes

- Tensor dimension mismatches during embedding may occur but are generally non-fatal
- Async operation requires `nest_asyncio` in interactive Python environments
- The graph structure enables both semantic search and relationship traversal
- All processing occurs locally, ensuring data privacy and offline capability

This implementation provides a foundation for building sophisticated knowledge management systems that transform unstructured text into interconnected semantic networks.
