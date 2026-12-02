"""
One-time fetch of the FiQA-2018 benchmark from the HuggingFace BeIR repos.

FiQA is a financial question answering benchmark: real finance questions
('Where should I park my rainy-day fund?') retrieved against forum posts and
opinion articles. 57,638 corpus docs, 648 test queries, ~2.6 relevant docs
per query. It is the closest stand-in BEIR has for a business knowledge base.

More info: https://sites.google.com/view/fiqa
"""
# %%
from pathlib import Path
import pandas as pd
from datasets import load_dataset

DATA_DIR = Path(__file__).parent / "fiqa"
DATA_DIR.mkdir(exist_ok=True)

# Cap the corpus for faster local embedding. Docs referenced by qrels are
# always kept so evaluation stays valid; the rest are randomly sampled.
# Set to None to keep the full corpus (~57,638 docs).
MAX_DOCS = 5000


# --------------------------------------------------------------
# Step 1: Pull the three pieces of a BEIR dataset
# --------------------------------------------------------------

# Every BEIR benchmark ships in the same shape:
#   - corpus: the documents to search over
#   - queries: the user queries
#   - qrels: the ground-truth (query_id, doc_id, relevance) triples

corpus = load_dataset("BeIR/fiqa", "corpus", split="corpus").to_pandas()
queries = load_dataset("BeIR/fiqa", "queries", split="queries").to_pandas()
qrels = load_dataset("BeIR/fiqa-qrels", split="test").to_pandas()


# --------------------------------------------------------------
# Step 2: Optionally shrink the corpus for faster local runs
# --------------------------------------------------------------

# Keep every doc that qrels marks relevant (so NDCG stays meaningful), then
# top up with a random sample of the remaining docs until we reach MAX_DOCS.
if MAX_DOCS is not None and len(corpus) > MAX_DOCS:
    relevant_ids = set(qrels["corpus-id"].astype(str))
    is_relevant = corpus["_id"].astype(str).isin(relevant_ids)
    kept = corpus[is_relevant]
    filler_pool = corpus[~is_relevant]
    n_fill = max(0, MAX_DOCS - len(kept))
    filler = filler_pool.sample(n=min(n_fill, len(filler_pool)), random_state=42)
    corpus = pd.concat([kept, filler]).sort_index().reset_index(drop=True)
    print(f"Subsampled corpus -> {len(corpus)} docs "
          f"({len(kept)} relevant + {len(filler)} random)")


# --------------------------------------------------------------
# Step 3: Cache as parquet so the other files load instantly
# --------------------------------------------------------------

corpus.to_parquet(DATA_DIR / "corpus.parquet")
queries.to_parquet(DATA_DIR / "queries.parquet")
qrels.to_parquet(DATA_DIR / "qrels.parquet")


if __name__ == "__main__":
    print(f"Corpus:  {len(corpus):>6} docs    -> {DATA_DIR / 'corpus.parquet'}")
    print(f"Queries: {len(queries):>6} queries -> {DATA_DIR / 'queries.parquet'}")
    print(f"Qrels:   {len(qrels):>6} judgments -> {DATA_DIR / 'qrels.parquet'}")
