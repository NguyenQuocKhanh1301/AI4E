from __future__ import annotations


def load_embedding_model(model_name: str = "BAAI/bge-m3"):
    """Load the optional embedding model with a clear dependency error."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers to use dense embeddings.") from exc
    return SentenceTransformer(model_name)


def encode_texts(texts: list[str], model_name: str = "BAAI/bge-m3") -> list[list[float]]:
    model = load_embedding_model(model_name)
    return model.encode(texts, normalize_embeddings=True).tolist()


__all__ = ["encode_texts", "load_embedding_model"]
