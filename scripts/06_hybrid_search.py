import math
import os
import re

import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10
RRF_K = 60


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


corpus = (df["title"] + " " + df["abstract"]).tolist()
tokenized_corpus = [tokenize(text) for text in corpus]
bm25 = BM25Okapi(tokenized_corpus)


def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    scores = bm25.get_scores(tokenize(query))
    order = scores.argsort()[::-1][:top_k]
    return [(f"paper_{idx}", float(scores[idx])) for idx in order]


def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    vector = model.encode([query], normalize_embeddings=True)[0].astype(float).tolist()
    result = index.query(vector=vector, top_k=top_k, include_metadata=False)
    return [(match["id"], float(match["score"])) for match in result["matches"]]


def reciprocal_rank_fusion(rankings: list[list[tuple[str, float]]], k: int = RRF_K, top_k: int = 5):
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]


def row_for_doc_id(doc_id: str):
    idx = int(doc_id.split("_")[1])
    return df.iloc[idx]


def print_results(title: str, results, show_rrf: bool = False) -> None:
    print(f"\n=== {title} ===")
    for place, item in enumerate(results[:5], start=1):
        doc_id, score = item
        row = row_for_doc_id(doc_id)
        score_name = "rrf" if show_rrf else "score"
        print(f"{place}. {score_name}={score:.4f} {doc_id}")
        print(f"   {row['title']}")
        print(f"   category={row['category']}, year={row['year']}")


def run_query(query: str, rrf_k: int = RRF_K) -> None:
    bm25_results = bm25_search(query)
    vector_results = vector_search(query)
    hybrid_results = reciprocal_rank_fusion([bm25_results, vector_results], k=rrf_k)

    print(f"\n\nЗапит: {query}")
    print_results("BM25", bm25_results)
    print_results("Векторний пошук", vector_results)
    print_results(f"Гібридний пошук RRF k={rrf_k}", hybrid_results, show_rrf=True)


def compare_rrf_k(query: str) -> None:
    bm25_results = bm25_search(query)
    vector_results = vector_search(query)
    top_60 = reciprocal_rank_fusion([bm25_results, vector_results], k=60)
    top_1 = reciprocal_rank_fusion([bm25_results, vector_results], k=1)

    print(f"\n=== Вплив k для запиту: {query} ===")
    print("k=60:", [doc_id for doc_id, _ in top_60])
    print("k=1 :", [doc_id for doc_id, _ in top_1])
    print(f"math.isclose приклад для першого score: {math.isclose(top_60[0][1], top_1[0][1])}")


def main() -> None:
    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text",
    ]
    for query in queries:
        run_query(query)
    compare_rrf_k(queries[0])


if __name__ == "__main__":
    main()
