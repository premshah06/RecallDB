from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import uvicorn
import os

app = FastAPI(
    title="AI Memory Store API",
    description="High-performance vector similarity search engine for AI applications",
    version="1.0.0",
)

# Lazy-initialized store to avoid loading model at import time
_store = None

def get_store():
    global _store
    if _store is None:
        from .client import AIMemoryClient
        _store = AIMemoryClient()
    return _store


class MemoryCreate(BaseModel):
    content: str
    metadata: Optional[Dict[str, str]] = Field(default_factory=dict)


class SearchQuery(BaseModel):
    query: str
    k: int = Field(default=10, ge=1, le=1000)
    threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    filter: Optional[Dict[str, str]] = Field(default_factory=dict)


@app.post("/memories")
async def add_memory(item: MemoryCreate):
    try:
        store = get_store()
        memory_id = store.add(item.content, item.metadata)
        return {"id": memory_id, "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
async def search_memories(q: SearchQuery):
    try:
        store = get_store()
        results = store.search(q.query, q.k, q.threshold, q.filter)
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    store = get_store()
    cpp_stats = store.store.get_stats()
    return {
        "total_entries": cpp_stats.total_entries,
        "dimension": cpp_stats.dimension,
        "index_type": str(cpp_stats.index_type),
        "memory_usage_bytes": cpp_stats.memory_usage_bytes,
    }


@app.post("/save")
async def save_store(path: str = Query(default="store.ams")):
    store = get_store()
    store.save(path)
    return {"status": "saved", "path": path}


@app.post("/load")
async def load_store(path: str = Query(default="store.ams")):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    store = get_store()
    store.load(path)
    return {"status": "loaded", "path": path}


@app.delete("/memories")
async def clear_memories():
    store = get_store()
    store.store.clear()
    return {"status": "cleared"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
