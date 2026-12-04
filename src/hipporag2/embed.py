import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CACHE_DIR = Path("cache")
CORPUS_PATH = Path("data/processed/corpus.json")

_model = None 

def get_model():
    """Load the embedding model the first time it's needed."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str], show_progress: bool = False) -> np.ndarray:
    """Turn a list of texts into normalized vectors (one row per text)."""
    return get_model().encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )


def embed_corpus() -> np.ndarray:
    """Embed every passage once and cache the result to disk."""
    CACHE_DIR.mkdir(exist_ok=True)
    out_path = CACHE_DIR / "passage_embeddings.npy"

    if out_path.exists():
        print("Found cached embeddings, loading them.")
        return np.load(out_path)

    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = json.load(f)

    texts = [p["title"] + "\n" + p["text"] for p in corpus]
    print(f"Embedding {len(texts)} passages (this takes a few minutes)...")
    vectors = embed_texts(texts, show_progress=True)
    np.save(out_path, vectors)
    return vectors


if __name__ == "__main__":
    vectors = embed_corpus()
    print("Shape:", vectors.shape)
    print("Length of first vector:", round(float(np.linalg.norm(vectors[0])), 4))