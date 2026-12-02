"""
Dense retrieval. Embed every document once with BAAI/bge-small-en-v1.5 run
locally via sentence-transformers, cache the matrix as numpy, then answer
queries by cosine similarity.

Dense embeddings catch paraphrase. A query that says 'park my emergency fund'
matches a document that says 'safe place for short-term savings', even though
no word overlaps. They lose on exact symbols and rare terms (the BM25 win
condition: ticker symbols, tax form codes, regulation names).

More info: https://huggingface.co/BAAI/bge-small-en-v1.5
"""
# %%
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# BGE retrieval works best when the query carries this instruction prefix; the
# corpus documents are embedded as-is.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Loaded once. First run downloads the model (~130MB) from the HF hub, then it
# is cached locally. Runs on GPU automatically if torch sees one, else CPU.
model = SentenceTransformer(EMBEDDING_MODEL)

DATA_DIR = Path(__file__).parent / "data" / "fiqa"
INDEX_DIR = Path(__file__).parent / "indexes" / "dense"
INDEX_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------
# Step 1: Embed the corpus in batches
# --------------------------------------------------------------


def embed_batch(texts: list[str], show_progress: bool = False) -> np.ndarray:
    """Embed a list of texts and return a (len(texts), 384) float32 array."""
    return model.encode(
        texts,
        batch_size=256,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
    ).astype(np.float32)


def build_index(doc_texts: list[str]) -> np.ndarray:
    """Embed the full corpus with a progress bar into one (N, 384) matrix."""
    return embed_batch(doc_texts, show_progress=True)


# --------------------------------------------------------------
# Step 2: Build or load the cached embedding matrix
# --------------------------------------------------------------

corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
doc_ids = corpus["_id"].tolist()

# ~38 FiQA docs have blank text; we swap in a placeholder so the encoder always
# gets non-empty input and the row order stays aligned with the BM25 index
# (which tolerates empty text just fine).
doc_texts = [t.strip() or "[empty document]" for t in corpus["text"].tolist()]

embeddings_path = INDEX_DIR / "embeddings.npy"
if embeddings_path.exists():
    print(f"Loading cached embeddings from {embeddings_path}")
    doc_embeddings = np.load(embeddings_path)
else:
    print(f"Embedding {len(doc_texts)} docs with {EMBEDDING_MODEL}")
    doc_embeddings = build_index(doc_texts)
    np.save(embeddings_path, doc_embeddings)

# Pre-normalize once so cosine similarity becomes a single dot product later.
doc_embeddings_normed = doc_embeddings / np.linalg.norm(
    doc_embeddings, axis=1, keepdims=True
)

# --------------------------------------------------------------
# Step 3: Query by cosine similarity
# --------------------------------------------------------------


def search_dense(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the top-k (doc_id, similarity) pairs for a query."""
    query_vec = embed_batch([QUERY_PREFIX + query])[0]
    query_vec /= np.linalg.norm(query_vec)
    scores = doc_embeddings_normed @ query_vec
    top_k = np.argsort(-scores)[:k]
    return [(doc_ids[i], float(scores[i])) for i in top_k]


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"\nQuery: {query}\n")
    for i, (doc_id, score) in enumerate(search_dense(query, k=5), 1):
        text = corpus.loc[corpus["_id"] == doc_id, "text"].iloc[0]
        print(f"{i}. [{score:.3f}] {doc_id} {text}\n")
