import os
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm


load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200
METRIC = "cosine"


def wait_until_ready(pc: Pinecone, index_name: str) -> None:
    while True:
        description = pc.describe_index(index_name)
        if description.status["ready"]:
            return
        print("Чекаємо, поки Pinecone створить індекс...")
        time.sleep(5)


def main() -> None:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    existing_indexes = [item["name"] for item in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Створено індекс {INDEX_NAME}")

    wait_until_ready(pc, INDEX_NAME)
    index = pc.Index(INDEX_NAME)

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    embeddings = np.load(INPUT_EMBEDDINGS)
    if len(df) != len(embeddings):
        raise ValueError(f"Кількість рядків ({len(df)}) не збігається з ембеддингами ({len(embeddings)})")

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Завантажуємо в Pinecone"):
        batch = []
        end = min(start + BATCH_SIZE, len(df))
        for i in range(start, end):
            row = df.iloc[i]
            batch.append(
                {
                    "id": f"paper_{i}",
                    "values": embeddings[i].astype(float).tolist(),
                    "metadata": {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"]),
                        "abstract": str(row["abstract"])[:500],
                        "authors": str(row["authors"])[:200],
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                    },
                }
            )
        index.upsert(vectors=batch)

    stats = index.describe_index_stats()
    print(f"Векторів в індексі: {stats['total_vector_count']}")


if __name__ == "__main__":
    main()
