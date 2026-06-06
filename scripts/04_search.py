import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
QUERY = "teaching machines to recognize objects in pictures"


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def encode_query(query: str) -> list[float]:
    vector = model.encode([query], normalize_embeddings=True)[0]
    return vector.astype(float).tolist()


def print_pinecone_results(title: str, result) -> None:
    print(f"\n=== {title} ===")
    for place, match in enumerate(result["matches"], start=1):
        meta = match["metadata"]
        print(f"{place}. score={match['score']:.4f}")
        print(f"   {meta['title']}")
        print(f"   category={meta['category']}, year={meta['year']}")
        print(f"   abstract={meta['abstract'][:220]}...")


def search_pinecone(query: str, title: str, filter_expr: dict | None = None) -> None:
    result = index.query(
        vector=encode_query(query),
        top_k=TOP_K,
        include_metadata=True,
        filter=filter_expr,
    )
    print_pinecone_results(title, result)


def print_local_top(title: str, scores: np.ndarray, reverse: bool = True) -> list[int]:
    order = np.argsort(scores)
    if reverse:
        order = order[::-1]
    top = order[:TOP_K]

    print(f"\n=== {title} ===")
    for place, idx in enumerate(top, start=1):
        row = df.iloc[idx]
        print(f"{place}. score={scores[idx]:.4f} id=paper_{idx}")
        print(f"   {row['title']}")
        print(f"   category={row['category']}, year={row['year']}")
    return top.tolist()


def compare_local_metrics(query: str) -> None:
    embeddings = np.load("embeddings/embeddings.npy")
    q = np.asarray(model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)

    cosine_scores = embeddings @ q
    dot_scores = embeddings @ q
    l2_distances = np.linalg.norm(embeddings - q, axis=1)

    cosine_top = print_local_top("Локально: cosine similarity", cosine_scores, reverse=True)
    dot_top = print_local_top("Локально: dot product", dot_scores, reverse=True)
    l2_top = print_local_top("Локально: L2 distance", l2_distances, reverse=False)

    print("\n=== Порівняння ===")
    print(f"cosine == dot: {cosine_top == dot_top}")
    print(f"cosine == L2: {cosine_top == l2_top}")


def main() -> None:
    search_pinecone(QUERY, "Чистий семантичний пошук")

    recent_year = int(df["year"].max()) - 5
    search_pinecone(
        "reinforcement learning agents policy reward",
        "Фільтр A: reinforcement learning, останні 5 років, cs.LG",
        {"category": {"$eq": "cs.LG"}, "year": {"$gte": recent_year}},
    )
    search_pinecone(
        QUERY,
        "Фільтр B: старі статті до 2015 року",
        {"year": {"$lt": 2015}},
    )

    print("\nФільтр A шукає свіжіші роботи з конкретної ML-категорії.")
    print("Фільтр B прибирає нові статті, тому видача більше схожа на старіші напрями і терміни.")
    compare_local_metrics(QUERY)


if __name__ == "__main__":
    main()
