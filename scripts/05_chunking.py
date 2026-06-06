import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
BATCH_SIZE = 200
FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def fixed_chunks(text: str, size: int = 90, overlap: int = 20) -> list[str]:
    words = text.split()
    chunks = []
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        chunk = words[start : start + size]
        if chunk:
            chunks.append(" ".join(chunk))
    return chunks


def semantic_chunks(text: str, max_words: int = 110) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks = []
    current = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence.split())
        if current and current_len + sentence_len > max_words:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += sentence_len

    if current:
        chunks.append(" ".join(current))
    return chunks


def ensure_index(index_name: str):
    existing = [item["name"] for item in pc.list_indexes()]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Створено індекс {index_name}")

    while True:
        description = pc.describe_index(index_name)
        if description.status["ready"]:
            return pc.Index(index_name)
        print(f"Чекаємо індекс {index_name}...")
        time.sleep(5)


def build_chunk_rows(strategy: str, chunker) -> list[dict]:
    longest = df.assign(words=df["abstract"].str.split().str.len()).nlargest(30, "words")
    rows = []
    for source_idx, row in longest.iterrows():
        text = f"{row['title']} [SEP] {row['abstract']}"
        for chunk_idx, chunk in enumerate(chunker(text)):
            rows.append(
                {
                    "id": f"{strategy}_{source_idx}_{chunk_idx}",
                    "text": chunk,
                    "metadata": {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"]),
                        "chunk": chunk[:1000],
                        "chunk_no": int(chunk_idx),
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                    },
                }
            )
    return rows


def upload_chunks(index_name: str, rows: list[dict]) -> None:
    index = ensure_index(index_name)
    texts = [row["text"] for row in rows]
    vectors = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

    for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"Завантажуємо {index_name}"):
        batch = []
        end = min(start + BATCH_SIZE, len(rows))
        for i in range(start, end):
            batch.append(
                {
                    "id": rows[i]["id"],
                    "values": vectors[i].astype(float).tolist(),
                    "metadata": rows[i]["metadata"],
                }
            )
        index.upsert(vectors=batch)

    print(f"{index_name}: завантажено чанків {len(rows)}")


def search_chunks(index_name: str, query: str) -> None:
    index = pc.Index(index_name)
    vector = model.encode([query], normalize_embeddings=True)[0].astype(float).tolist()
    result = index.query(vector=vector, top_k=5, include_metadata=True)

    print(f"\n=== {index_name}: {query} ===")
    for place, match in enumerate(result["matches"], start=1):
        meta = match["metadata"]
        print(f"{place}. score={match['score']:.4f} {meta['title']}")
        print(f"   {meta['chunk'][:260]}...")


def main() -> None:
    fixed_rows = build_chunk_rows("fixed", fixed_chunks)
    semantic_rows = build_chunk_rows("semantic", semantic_chunks)

    print(f"Fixed-size chunks: {len(fixed_rows)}")
    print(f"Semantic chunks: {len(semantic_rows)}")

    upload_chunks(FIXED_INDEX, fixed_rows)
    upload_chunks(SEMANTIC_INDEX, semantic_rows)

    queries = [
        "quantum field theory symmetry",
        "neural networks for image recognition",
        "optimization methods for machine learning",
    ]
    for query in queries:
        search_chunks(FIXED_INDEX, query)
        search_chunks(SEMANTIC_INDEX, query)


if __name__ == "__main__":
    main()
