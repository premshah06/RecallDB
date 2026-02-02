# AI Memory Store

A high-performance vector similarity search engine built in C++ with Python bindings. Designed for AI applications that require semantic memory — such as RAG (Retrieval Augmented Generation) pipelines, chatbot memory, recommendation systems, and knowledge bases.

---

## Table of Contents

- [Overview](#overview)
- [System Design](#system-design)
  - [Architecture](#architecture)
  - [Core Components](#core-components)
  - [Data Flow](#data-flow)
  - [Indexing Strategies](#indexing-strategies)
  - [Thread Safety Model](#thread-safety-model)
  - [Persistence Format](#persistence-format)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Build](#build)
  - [Environment Setup](#environment-setup)
- [Usage Examples](#usage-examples)
  - [Python Client](#python-client)
  - [REST API](#rest-api)
  - [CLI](#cli)
  - [C++ Direct Usage](#c-direct-usage)
- [API Reference](#api-reference)
  - [Python Client API](#python-client-api)
  - [REST Endpoints](#rest-endpoints)
  - [C++ API](#c-api)
- [Project Structure](#project-structure)
- [Performance](#performance)
- [License](#license)

---

## Overview

AI Memory Store provides a vector database engine optimized for storing and retrieving high-dimensional embeddings. It combines the raw speed of C++ for vector operations and index structures with the convenience of Python for embedding generation and application integration.

**Key capabilities:**

- **Multiple indexing algorithms** — Brute Force (exact), KD-Tree (exact, low-dim), HNSW (approximate, high-recall)
- **Automatic embedding generation** — Integrates with `sentence-transformers` to convert text to vectors
- **Thread-safe** — Concurrent read access with exclusive write locking via `shared_mutex`
- **Binary persistence** — Custom `.ams` format for fast save/load
- **REST API** — FastAPI server for network access
- **CLI** — Command-line interface for quick operations

---

## System Design

### Architecture

The system follows a layered architecture where each layer has clear responsibilities:

```
┌─────────────────────────────────────────────────────┐
│                   Application Layer                  │
│   ┌──────────┐   ┌──────────┐   ┌──────────────┐   │
│   │   CLI    │   │ REST API │   │ Python Client│   │
│   │ (cli.py) │   │(server.py│   │ (client.py)  │   │
│   └────┬─────┘   └────┬─────┘   └──────┬───────┘   │
│        │              │                 │            │
│        └──────────────┼─────────────────┘            │
│                       │                              │
│              ┌────────▼────────┐                     │
│              │  Embedding Model │                    │
│              │ (sentence-       │                    │
│              │  transformers)   │                    │
│              └────────┬────────┘                     │
├───────────────────────┼─────────────────────────────┤
│                 Binding Layer                        │
│              ┌────────▼────────┐                     │
│              │    pybind11     │                     │
│              │  (bindings.cpp) │                     │
│              └────────┬────────┘                     │
├───────────────────────┼─────────────────────────────┤
│                  C++ Core Engine                     │
│              ┌────────▼────────┐                     │
│              │  MemoryStore    │ ◄── Thread-safe     │
│              │  (Facade)       │     entry point     │
│              └───┬────────┬───┘                      │
│         ┌────────▼──┐  ┌──▼──────────┐              │
│         │  Entry    │  │   Index      │              │
│         │  Storage  │  │   Layer      │              │
│         │(hash map) │  │             │              │
│         └───────────┘  │ ┌─────────┐ │              │
│                        │ │BruteForce│ │              │
│                        │ ├─────────┤ │              │
│                        │ │ KD-Tree │ │              │
│                        │ ├─────────┤ │              │
│                        │ │  HNSW   │ │              │
│                        │ └─────────┘ │              │
│                        └─────────────┘              │
│              ┌─────────────────────┐                 │
│              │    Vector Engine    │ ◄── Similarity  │
│              │ (dot, cosine, L2)  │     computation  │
│              └─────────────────────┘                 │
├─────────────────────────────────────────────────────┤
│                  Storage Layer                       │
│              ┌─────────────────────┐                 │
│              │  Binary .ams File   │                 │
│              │  (serialize/deser)  │                 │
│              └─────────────────────┘                 │
└─────────────────────────────────────────────────────┘
```

### Core Components

#### 1. Vector Engine (`vector.hpp` / `vector.cpp`)

The fundamental data type. Stores a dense float vector with a string ID.

| Operation            | Description                                       | Complexity |
|----------------------|---------------------------------------------------|------------|
| `dot()`              | Dot product (loop-unrolled for auto-vectorization)| O(d)       |
| `cosine_similarity()`| Single-pass cosine similarity (fused norms)       | O(d)       |
| `euclidean_distance()`| L2 distance                                      | O(d)       |
| `normalize()`        | In-place L2 normalization                         | O(d)       |
| `serialize()`        | Binary serialization to stream                    | O(d)       |

*Where `d` = vector dimension.*

#### 2. Memory Entry (`memory_entry.hpp` / `memory_entry.cpp`)

Wraps a `Vector` with rich metadata:

```
MemoryEntry {
    Vector    embedding       // The dense vector
    string    content         // Original text content
    map       metadata        // Key-value string metadata
    timestamp created_at      // Creation time
    timestamp accessed_at     // Last access time
    uint32    access_count    // Number of times accessed
}
```

#### 3. Index Layer (`index/`)

All indices implement the `BaseIndex` interface:

```cpp
class BaseIndex {
    virtual void add(const Vector& vec) = 0;
    virtual void remove(const string& id) = 0;
    virtual vector<SearchResult> search(const Vector& query, size_t k, float threshold) const = 0;
    virtual void build() = 0;
    virtual void clear() = 0;
    virtual size_t size() const = 0;
    virtual void save(const string& path) const = 0;
    virtual void load(const string& path) = 0;
};
```

#### 4. Memory Store (`memory_store.hpp` / `memory_store.cpp`)

The main facade that ties everything together. Manages entries in an `unordered_map` and delegates search to the selected index. Provides thread-safe access via `shared_mutex`.

### Data Flow

**Adding a memory:**

```
User text ──► sentence-transformers ──► float[] embedding
                                            │
                                            ▼
                              MemoryStore::add(embedding, content, metadata)
                                            │
                                   ┌────────┴────────┐
                                   ▼                  ▼
                            entries_ map         index_->add()
                          (stores full entry)   (stores vector for search)
```

**Searching:**

```
User query ──► sentence-transformers ──► float[] query_embedding
                                              │
                                              ▼
                                MemoryStore::search(query, k, threshold, filter)
                                              │
                                              ▼
                                      index_->search(query, k*3)
                                              │
                                              ▼
                                    Raw SearchResults (id, score)
                                              │
                                              ▼
                                   Metadata filter applied
                                              │
                                              ▼
                                  MemorySearchResults returned
                                   (id, content, score, metadata)
```

### Indexing Strategies

#### Brute Force Index

The simplest approach — compares the query against every stored vector.

| Property       | Value                    |
|----------------|--------------------------|
| Search         | O(n * d)                 |
| Insert         | O(1)                     |
| Remove         | O(1) (swap-and-pop)      |
| Memory         | O(n * d)                 |
| Accuracy       | 100% exact               |
| Best for       | Small datasets (< 10K)   |

#### KD-Tree Index

A binary space-partitioning tree. Each internal node splits the space along one dimension.

| Property       | Value                        |
|----------------|------------------------------|
| Search         | O(log n) avg, O(n) worst     |
| Insert         | O(1) (lazy, requires rebuild)|
| Remove         | O(n) (triggers rebuild)      |
| Build          | O(n log n)                   |
| Accuracy       | 100% exact                   |
| Best for       | Low-dimensional vectors (< 20d) |

The tree uses cosine-similarity-aware pruning: it skips subtrees when the splitting-plane distance exceeds a bound derived from the current worst result.

#### HNSW Index (Hierarchical Navigable Small World)

State-of-the-art approximate nearest neighbor search using a multi-layer navigable graph.

| Property       | Value                              |
|----------------|-------------------------------------|
| Search         | O(log n) with high recall           |
| Insert         | O(log n) amortized                  |
| Remove         | O(n) (triggers graph rebuild)       |
| Build          | O(n log n)                          |
| Accuracy       | ~95%+ recall (tunable)              |
| Best for       | Large datasets, high dimensions     |

**Key parameters:**

| Parameter         | Default | Description                         |
|-------------------|---------|-------------------------------------|
| `M`               | 16      | Max connections per node per layer   |
| `ef_construction` | 200     | Beam width during graph construction |
| `ef_search`       | 50      | Beam width during search             |

Higher `ef_search` increases recall at the cost of latency. The graph has multiple layers; upper layers provide long-range links for fast traversal, while layer 0 contains fine-grained connections.

```
Level 2:    [A] ─────────────────────── [D]
             │                            │
Level 1:    [A] ───── [B] ───── [C] ─── [D]
             │         │         │        │
Level 0:    [A]─[E]─[B]─[F]─[C]─[G]─[H]─[D]
```

Connection trimming removes the *least similar* neighbor when a node exceeds its connection budget, maintaining graph quality.

### Thread Safety Model

```
                    ┌──────────────────────┐
                    │    shared_mutex       │
                    ├──────────────────────┤
  Readers           │  shared_lock         │  ◄── search(), get(), size(), save(), get_stats()
  (concurrent)      │  (multiple readers   │
                    │   at once)           │
                    ├──────────────────────┤
  Writers           │  unique_lock         │  ◄── add(), remove(), load(), clear(), rebuild_index()
  (exclusive)       │  (single writer,     │
                    │   blocks readers)    │
                    └──────────────────────┘
```

- Read operations (`search`, `get`, `size`, `save`, `get_stats`) use `shared_lock` — multiple threads can read concurrently.
- Write operations (`add`, `remove`, `load`, `clear`, `rebuild_index`) use `unique_lock` — exclusive access, blocks all other operations.
- The HNSW index has its own internal `shared_mutex` for fine-grained locking of graph operations.
- UUID generation uses a mutex-protected RNG for thread safety.

### Persistence Format

The `.ams` (AI Memory Store) binary format:

```
┌─────────────────────────────────────────┐
│ Header                                  │
│   Magic: "AMS1" (4 bytes)              │
│   Dimension: uint32 (4 bytes)          │
│   Entry Count: uint64 (8 bytes)        │
├─────────────────────────────────────────┤
│ Entry 1                                │
│   Vector:                              │
│     ID length: uint32                  │
│     ID: string bytes                   │
│     Dimension: uint32                  │
│     Data: float[dimension]             │
│   Content length: uint32               │
│   Content: string bytes                │
│   Metadata count: uint32               │
│     For each: key_len + key +          │
│               val_len + val            │
│   Created timestamp: time_t            │
│   Accessed timestamp: time_t           │
│   Access count: uint32                 │
├─────────────────────────────────────────┤
│ Entry 2 ...                            │
└─────────────────────────────────────────┘
```

---

## Getting Started

### Prerequisites

- **C++17** compatible compiler (GCC 7+, Clang 5+, MSVC 2017+)
- **CMake** 3.12+
- **Python** 3.8+
- **pybind11** (for Python bindings)

Python packages:
- `sentence-transformers`
- `fastapi`
- `uvicorn`
- `numpy`
- `pybind11`

### Build

```bash
# Automated build
chmod +x scripts/build.sh
./scripts/build.sh

# Or manual build
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

This produces:
- `libaimemory_core.a` — Static C++ library
- `aimemory.cpython-*.so` — Python extension module
- `test_vector` — C++ test executable

### Environment Setup

```bash
# Install all dependencies (macOS/Linux)
chmod +x scripts/setup_env.sh
./scripts/setup_env.sh

# Or manually
brew install cmake pybind11          # macOS
pip install sentence-transformers fastapi uvicorn numpy pybind11
```

### Run Tests

```bash
# C++ tests
cd build && ctest

# Python tests
python -m pytest tests/python/
```

---

## Usage Examples

### Python Client

The Python client provides automatic text-to-embedding conversion using `sentence-transformers`.

#### Basic Usage

```python
from python.client import AIMemoryClient

# Initialize with HNSW index (default, best for most use cases)
client = AIMemoryClient(index_type="hnsw")

# Store memories — embeddings are generated automatically
client.remember("The user prefers dark mode interfaces", category="preference")
client.remember("The user's favorite language is Python", category="preference")
client.remember("Meeting with the design team is on Friday", category="calendar")
client.remember("The capital of France is Paris", category="fact")

# Search by semantic similarity
results = client.recall("What are the user's UI preferences?")
for r in results:
    print(f"  [{r['score']:.4f}] {r['content']}")
# Output:
#   [0.8234] The user prefers dark mode interfaces
#   [0.5121] The user's favorite language is Python
```

#### Batch Operations

```python
# Add many memories at once (much faster — single model.encode call)
contents = [
    "Python was created by Guido van Rossum",
    "JavaScript is the language of the web",
    "Rust focuses on memory safety",
    "Go was designed at Google",
]
metadata = [
    {"category": "programming", "topic": "python"},
    {"category": "programming", "topic": "javascript"},
    {"category": "programming", "topic": "rust"},
    {"category": "programming", "topic": "go"},
]
ids = client.add_batch(contents, metadata)
print(f"Added {len(ids)} memories")
```

#### Filtered Search

```python
# Search with metadata filters — only returns entries matching ALL filter keys
results = client.search(
    "memory safe language",
    k=5,
    threshold=0.3,                      # Minimum similarity score
    filter={"category": "programming"}  # Only search programming entries
)
for r in results:
    print(f"  [{r['score']:.4f}] {r['content']} (topic: {r['metadata'].get('topic', 'N/A')})")
# Output:
#   [0.7512] Rust focuses on memory safety (topic: rust)
```

#### Persistence

```python
# Save to disk
client.save("my_memories.ams")

# Load from disk (in a new session)
client2 = AIMemoryClient()
client2.load("my_memories.ams")
results = client2.recall("memory safety")
```

#### Choosing an Index Type

```python
# Brute Force — exact results, best for small datasets (< 10K entries)
client_bf = AIMemoryClient(index_type="brute_force")

# KD-Tree — exact results, best for low-dimensional embeddings
client_kd = AIMemoryClient(index_type="kdtree")

# HNSW — approximate results with ~95% recall, best for large datasets
client_hnsw = AIMemoryClient(index_type="hnsw")
```

### REST API

Start the server:

```bash
python -m python.server
# Server starts at http://localhost:8000
```

#### Add a Memory

```bash
curl -X POST http://localhost:8000/memories \
  -H "Content-Type: application/json" \
  -d '{"content": "The user likes dark mode", "metadata": {"category": "preference"}}'
```

Response:
```json
{"id": "mem_a1b2c3d4-...", "status": "success"}
```

#### Search Memories

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "UI preferences", "k": 5, "threshold": 0.3}'
```

Response:
```json
{
  "results": [
    {
      "id": "mem_a1b2c3d4-...",
      "content": "The user likes dark mode",
      "score": 0.8234,
      "metadata": {"category": "preference"}
    }
  ]
}
```

#### Get Store Statistics

```bash
curl http://localhost:8000/stats
```

Response:
```json
{
  "total_entries": 42,
  "dimension": 384,
  "index_type": "IndexType.HNSW",
  "memory_usage_bytes": 1612800
}
```

#### Save and Load

```bash
# Save
curl -X POST "http://localhost:8000/save?path=backup.ams"

# Load
curl -X POST "http://localhost:8000/load?path=backup.ams"
```

#### Clear All Memories

```bash
curl -X DELETE http://localhost:8000/memories
```

### CLI

```bash
# Add a memory
python -m python.cli add "The user prefers dark mode" --meta '{"category": "preference"}'

# Search
python -m python.cli search "UI preferences" -k 5

# View statistics
python -m python.cli stats

# Save/Load
python -m python.cli save --path my_store.ams
python -m python.cli load --path my_store.ams
```

### C++ Direct Usage

For applications that need maximum performance without the Python layer:

```cpp
#include "memory_store.hpp"

int main() {
    // Create a store with 384-dimensional vectors using HNSW index
    MemoryStore store(384, IndexType::HNSW);

    // Add entries (you provide the embeddings)
    std::vector<float> embedding(384, 0.0f);
    // ... fill embedding from your model ...

    std::string id = store.add(
        embedding,
        "The user prefers dark mode",
        {{"category", "preference"}}
    );

    // Search
    std::vector<float> query_embedding(384, 0.0f);
    // ... fill query embedding ...

    auto results = store.search(query_embedding, /*k=*/5, /*threshold=*/0.3f);
    for (const auto& r : results) {
        std::cout << "[" << r.score << "] " << r.content << std::endl;
    }

    // Persist
    store.save("store.ams");

    // Load in a new session
    MemoryStore store2(384, IndexType::HNSW);
    store2.load("store.ams");

    return 0;
}
```

---

## API Reference

### Python Client API

#### `AIMemoryClient(dimension=384, index_type="hnsw", model_name="all-MiniLM-L6-v2")`

| Parameter    | Type   | Default             | Description                          |
|-------------|--------|---------------------|--------------------------------------|
| `dimension` | int    | 384                 | Embedding dimension (auto-detected from model) |
| `index_type`| str    | `"hnsw"`            | One of: `"brute_force"`, `"kdtree"`, `"hnsw"` |
| `model_name`| str    | `"all-MiniLM-L6-v2"`| Sentence-transformers model name     |

#### Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `add()` | `add(content: str, metadata: dict = None) -> str` | Add a memory, returns ID |
| `add_batch()` | `add_batch(contents: list, metadata_list: list = None) -> list` | Batch add, returns list of IDs |
| `search()` | `search(query: str, k: int = 10, threshold: float = 0.0, filter: dict = None) -> list` | Semantic search |
| `remember()` | `remember(content: str, **metadata) -> str` | Alias for `add()` with keyword metadata |
| `recall()` | `recall(query: str, k: int = 5) -> list` | Alias for `search()` |
| `save()` | `save(path: str)` | Save store to `.ams` file |
| `load()` | `load(path: str)` | Load store from `.ams` file |
| `__len__()` | `len(client)` | Returns number of stored entries |

### REST Endpoints

| Method   | Path         | Body                          | Description          |
|----------|--------------|-------------------------------|----------------------|
| `POST`   | `/memories`  | `{"content": str, "metadata": dict}` | Add a memory |
| `POST`   | `/search`    | `{"query": str, "k": int, "threshold": float, "filter": dict}` | Search |
| `GET`    | `/stats`     | —                             | Get store statistics |
| `POST`   | `/save`      | Query param: `path`           | Save store to disk   |
| `POST`   | `/load`      | Query param: `path`           | Load store from disk |
| `DELETE` | `/memories`  | —                             | Clear all memories   |

### C++ API

#### `MemoryStore(size_t dimension, IndexType type = IndexType::HNSW)`

| Method | Returns | Description |
|--------|---------|-------------|
| `add(embedding, content, metadata)` | `string` | Add entry, returns generated UUID |
| `search(query, k, threshold, filter)` | `vector<MemorySearchResult>` | Search with optional filtering |
| `remove(id)` | `bool` | Remove entry by ID |
| `get(id)` | `optional<MemoryEntry>` | Get entry by ID |
| `save(path)` | `void` | Serialize to binary file |
| `load(path)` | `void` | Deserialize from binary file |
| `size()` | `size_t` | Number of stored entries |
| `clear()` | `void` | Remove all entries |
| `rebuild_index()` | `void` | Force index rebuild |
| `get_stats()` | `MemoryStoreStats` | Get store statistics |

---

## Project Structure

```
AI Project/
├── include/                     # C++ headers
│   ├── vector.hpp               # Dense vector with similarity ops
│   ├── memory_entry.hpp         # Entry with metadata & timestamps
│   ├── memory_store.hpp         # Main store facade
│   ├── utils/
│   │   └── uuid.hpp             # Thread-safe UUID generation
│   └── index/
│       ├── base_index.hpp       # Abstract index interface
│       ├── brute_force_index.hpp
│       ├── kdtree_index.hpp
│       └── hnsw_index.hpp
│
├── src/                         # C++ implementations
│   ├── vector.cpp
│   ├── memory_entry.cpp
│   ├── memory_store.cpp
│   ├── bindings.cpp             # pybind11 Python bindings
│   ├── utils/
│   │   └── uuid.cpp
│   └── index/
│       ├── brute_force_index.cpp
│       ├── kdtree_index.cpp
│       └── hnsw_index.cpp
│
├── python/                      # Python layer
│   ├── __init__.py
│   ├── client.py                # High-level client with auto-embedding
│   ├── server.py                # FastAPI REST server
│   └── cli.py                   # Command-line interface
│
├── tests/
│   ├── cpp/
│   │   └── test_vector.cpp      # C++ unit tests
│   └── python/
│       └── test_client.py       # Python integration tests
│
├── scripts/
│   ├── build.sh                 # Build script
│   └── setup_env.sh             # Dependency installer
│
├── CMakeLists.txt               # CMake build configuration
├── DESIGN.md                    # Design specification
└── README.md                    # This file
```

---

## Performance

### Targets

| Metric          | Target                       | Index    |
|-----------------|------------------------------|----------|
| Search latency  | < 5 ms for 100K vectors      | HNSW     |
| Recall          | > 95%                        | HNSW     |
| Insert rate     | > 10K inserts/sec            | All      |

### Complexity Summary

| Operation | Brute Force | KD-Tree        | HNSW          |
|-----------|-------------|----------------|---------------|
| Search    | O(n*d)      | O(log n) avg   | O(log n)      |
| Insert    | O(1)        | O(1) amortized | O(log n)      |
| Remove    | O(1)        | O(n log n)     | O(n log n)    |
| Build     | N/A         | O(n log n)     | O(n log n)    |
| Memory    | O(n*d)      | O(n*d)         | O(n*(d + M))  |

*n = number of vectors, d = dimension, M = HNSW max connections*

### Optimizations Applied

- **Fused cosine similarity**: Computes dot product and both norms in a single pass over the data, halving memory reads
- **Loop unrolling**: Dot product uses 4-wide accumulation for compiler auto-vectorization
- **Multiplicative normalization**: `normalize()` computes `1/norm` once and multiplies, avoiding repeated division
- **Swap-and-pop deletion**: O(1) vector removal in Brute Force and KD-Tree indices
- **Move semantics**: Entry storage uses `emplace` and `std::move` to avoid unnecessary copies
- **Thread-safe UUID**: Mutex-protected RNG with stack-allocated char buffer (no `stringstream` overhead)
- **HNSW quality trimming**: Removes the *least similar* connection when trimming, maintaining graph quality
- **KD-Tree pruning**: Skips subtrees using split-plane distance bounds for cosine similarity

---

## License

MIT
