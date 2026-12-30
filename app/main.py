from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from FlagEmbedding import BGEM3FlagModel
from pydantic import BaseModel, Field
import torch
import yaml

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOCKFILE_PATH = os.getenv("MODEL_LOCKFILE", "deploy/model.lock")

state: dict = {
    "model": None,
    "model_info": {},
}


def load_lockfile_metadata() -> dict:
    """Read model metadata from deploy/model.lock if available."""
    path = Path(LOCKFILE_PATH)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return {
        "model_name": data.get("model_name"),
        "model_version": data.get("model_version"),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the BGE-M3 model once at startup and release it on shutdown."""
    if not Path(MODEL_DIR).exists():
        raise RuntimeError(f"Model directory not found: {MODEL_DIR}")

    use_fp16 = torch.cuda.is_available()
    state["model_info"] = load_lockfile_metadata()
    state["model"] = BGEM3FlagModel(MODEL_DIR, use_fp16=use_fp16)
    try:
        yield
    finally:
        state["model"] = None


app = FastAPI(
    title="Recalifix BGE-M3 Embedding Service",
    version="1.0.0",
    lifespan=lifespan,
)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128)
    batch_size: int = Field(default=12, ge=1, le=64)
    max_length: int = Field(default=512, ge=8, le=8192)
    return_dense: bool = True
    return_sparse: bool = False
    return_colbert_vecs: bool = False


class EmbedResponse(BaseModel):
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    dimension: Optional[int] = None
    dense_vecs: Optional[list[list[float]]] = None
    lexical_weights: Optional[list[dict[str, float]]] = None
    colbert_vecs: Optional[list[list[list[float]]]] = None


@app.get("/health")
def health():
    """Return service readiness and loaded model metadata."""
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        **state["model_info"],
    }


@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest):
    """Generate dense, sparse, and/or ColBERT embeddings for input texts."""
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not (
        request.return_dense
        or request.return_sparse
        or request.return_colbert_vecs
    ):
        raise HTTPException(
            status_code=400,
            detail="At least one of return_dense, return_sparse, or return_colbert_vecs must be true",
        )

    outputs = model.encode(
        request.texts,
        batch_size=request.batch_size,
        max_length=request.max_length,
        return_dense=request.return_dense,
        return_sparse=request.return_sparse,
        return_colbert_vecs=request.return_colbert_vecs,
    )

    dense_vecs = None
    dimension = None
    if request.return_dense and "dense_vecs" in outputs:
        dense_array = outputs["dense_vecs"]
        dense_vecs = dense_array.tolist()
        if len(dense_vecs) > 0:
            dimension = len(dense_vecs[0])

    lexical_weights = None
    if request.return_sparse and "lexical_weights" in outputs:
        lexical_weights = [
            {str(token): float(weight) for token, weight in item.items()}
            for item in outputs["lexical_weights"]
        ]

    colbert_vecs = None
    if request.return_colbert_vecs and "colbert_vecs" in outputs:
        colbert_vecs = [vec.tolist() for vec in outputs["colbert_vecs"]]

    return EmbedResponse(
        model_name=state["model_info"].get("model_name"),
        model_version=state["model_info"].get("model_version"),
        dimension=dimension,
        dense_vecs=dense_vecs,
        lexical_weights=lexical_weights,
        colbert_vecs=colbert_vecs,
    )
