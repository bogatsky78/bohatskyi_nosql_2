import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
METRIC = "cosine"
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
if not pc.has_index(INDEX_NAME):
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric=METRIC,
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Створено індекс {INDEX_NAME} (dim={VECTOR_DIM}, metric={METRIC})")
else:
    print(f"Індекс {INDEX_NAME} вже існує")

while not pc.describe_index(INDEX_NAME).status["ready"]:
    time.sleep(2)

desc = pc.describe_index(INDEX_NAME)
print(f"Параметри індексу: dimension={desc.dimension}, metric={desc.metric}, "
      f"cloud={desc.spec.serverless.cloud}, region={desc.spec.serverless.region}")
index = pc.Index(INDEX_NAME)

df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
assert len(df) == len(embeddings), "Кількість записів і ембеддингів не збігається"
print(f"Статей: {len(df)}, ембеддинги: {embeddings.shape}")

def build_vector(i: int, row) -> dict:
    return {
        "id": f"paper_{i}",
        "values": embeddings[i].tolist(),
        "metadata": {
            "arxiv_id": row.id,
            "title": row.title,
            "abstract": row.abstract[:500],
            "authors": row.authors[:200],
            "year": int(row.year),
            "category": row.category,
        },
    }

rows = list(df.itertuples(index=False))
for start in tqdm(range(0, len(rows), BATCH_SIZE), desc="Завантаження в Pinecone"):
    batch = [build_vector(i, rows[i]) for i in range(start, min(start + BATCH_SIZE, len(rows)))]
    index.upsert(vectors=batch)

for _ in range(60):
    stats = index.describe_index_stats()
    if stats.total_vector_count >= len(df):
        break
    time.sleep(2)

print(f"\nВсього векторів в індексі: {stats.total_vector_count}")
print(f"Приклад метаданих: {build_vector(0, rows[0])['metadata']}")
