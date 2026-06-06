import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def main() -> None:
    df = pd.read_parquet(INPUT_PARQUET)
    texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)

    print(f"Оброблено текстів: {len(texts)}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.4f}")
    print(f"Збережено в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
