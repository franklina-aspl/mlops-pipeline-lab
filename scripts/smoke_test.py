import math

from fastapi.testclient import TestClient

from app.main import app


def main():
    """Verify BGE-M3 dense, sparse, and ColBERT inference through FastAPI."""
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200, health_resp.text
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        print("Health check passed:", health_data)

        payload = {
            "texts": [
                "MLOps pipeline test sentence one.",
                "Recalifix BGE-M3 embedding smoke test.",
            ],
            "return_dense": True,
            "return_sparse": True,
            "return_colbert_vecs": True,
        }
        embed_resp = client.post("/embed", json=payload)
        assert embed_resp.status_code == 200, embed_resp.text
        data = embed_resp.json()

        dense_vecs = data["dense_vecs"]
        assert dense_vecs is not None and len(dense_vecs) == 2
        assert data["dimension"] == 1024, f"Unexpected dim: {data['dimension']}"
        assert all(math.isfinite(val) for vec in dense_vecs for val in vec)

        lexical_weights = data["lexical_weights"]
        assert lexical_weights is not None and len(lexical_weights) == 2
        assert all(len(item) > 0 for item in lexical_weights)

        colbert_vecs = data["colbert_vecs"]
        assert colbert_vecs is not None and len(colbert_vecs) == 2
        assert all(len(seq) > 0 and len(seq[0]) == 1024 for seq in colbert_vecs)

        print(
            "Smoke test passed:",
            f"dense_shape=({len(dense_vecs)}, {data['dimension']})",
            f"sparse_tokens={[len(x) for x in lexical_weights]}",
            f"colbert_tokens={[len(x) for x in colbert_vecs]}",
        )


if __name__ == "__main__":
    main()
