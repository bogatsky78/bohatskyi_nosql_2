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

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract

ABSTRACT_PREVIEW = 200


def encode_query(text: str) -> np.ndarray:
    return model.encode(text, normalize_embeddings=True, convert_to_numpy=True)


def paper_index(match_id: str) -> int:
    return int(match_id.split("_")[1])


def search(query: str, top_k: int = TOP_K, flt: dict | None = None) -> list:
    response = index.query(
        vector=encode_query(query).tolist(),
        top_k=top_k,
        filter=flt,
        include_metadata=True,
    )
    return response.matches


def print_matches(title: str, matches: list) -> None:
    print(f"\n=== {title} ===")
    if not matches:
        print("  (нічого не знайдено)")
    for rank, m in enumerate(matches, 1):
        md = m.metadata
        abstract = df.iloc[paper_index(m.id)]["abstract"]
        print(f"{rank}. [{m.score:.4f}] {md['title']}")
        print(f"   {md['category']} | {int(md['year'])} | {md['arxiv_id']}")
        print(f"   {abstract[:ABSTRACT_PREVIEW]}...")


print("\n" + "#" * 80)
print("# 1. Семантичний пошук")
print("#" * 80)

query = "teaching machines to recognize objects in pictures"
print(f"Запит: {query!r}")
print_matches("Топ-5 без фільтрів", search(query))


print("\n" + "#" * 80)
print("# 2. Пошук з фільтрами за метаданими")
print("#" * 80)

rl_query = "reinforcement learning agent learns a policy from rewards"
max_year = int(df["year"].max())
recent_from = max_year - 4
filter_a = {"category": {"$eq": "cs.LG"}, "year": {"$gte": recent_from}}
filter_b = {"year": {"$lt": 2015}}

print(f"Запит: {rl_query!r}")
matches_none = search(rl_query)
matches_a = search(rl_query, flt=filter_a)
matches_b = search(rl_query, flt=filter_b)

print_matches("Без фільтра", matches_none)
print_matches(f"A: cs.LG, {recent_from}-{max_year}  filter={filter_a}", matches_a)
print_matches(f"B: до 2015 року, будь-яка категорія  filter={filter_b}", matches_b)

ids_none = {m.id for m in matches_none}
ids_a = {m.id for m in matches_a}
ids_b = {m.id for m in matches_b}
print("\nПорівняння видачі:")
print(f"  Спільних між A і B: {len(ids_a & ids_b)}")
print(f"  Спільних 'без фільтра' і A: {len(ids_none & ids_a)}, 'без фільтра' і B: {len(ids_none & ids_b)}")
for name, ms in [("без фільтра", matches_none), ("A", matches_a), ("B", matches_b)]:
    if ms:
        scores = [m.score for m in ms]
        cats = sorted({m.metadata["category"] for m in ms})
        years = [int(m.metadata["year"]) for m in ms]
        print(f"  {name:12s} score {min(scores):.4f}-{max(scores):.4f}, роки {min(years)}-{max(years)}, категорії: {', '.join(cats)}")

n_a = int(((df["category"] == "cs.LG") & (df["year"] >= recent_from)).sum())
n_b = int((df["year"] < 2015).sum())
print(f"  Кандидатів після фільтра: A = {n_a}, B = {n_b} із {len(df)}")


print("\n" + "#" * 80)
print("# 3. Порівняння метрик схожості на локальних ембеддингах")
print("#" * 80)

embeddings = np.load("embeddings/embeddings.npy")
norms = np.linalg.norm(embeddings, axis=1)
print(f"Ембеддинги: {embeddings.shape}, норми: min={norms.min():.6f}, max={norms.max():.6f}")

metric_query = "teaching machines to recognize objects in pictures"
q = encode_query(metric_query)
print(f"Запит: {metric_query!r}, норма запиту: {np.linalg.norm(q):.6f}")

cosine = embeddings @ q / (norms * np.linalg.norm(q))
dot = embeddings @ q
l2 = np.linalg.norm(embeddings - q, axis=1)

rankings = {
    "cosine (більше = ближче)": np.argsort(-cosine)[:TOP_K],
    "dot product (більше = ближче)": np.argsort(-dot)[:TOP_K],
    "L2 distance (менше = ближче)": np.argsort(l2)[:TOP_K],
}
values = {
    "cosine (більше = ближче)": cosine,
    "dot product (більше = ближче)": dot,
    "L2 distance (менше = ближче)": l2,
}

for name, top in rankings.items():
    print(f"\n--- {name} ---")
    for rank, i in enumerate(top, 1):
        row = df.iloc[i]
        print(f"{rank}. [{values[name][i]:.4f}] {row['title'][:90]}  ({row['category']}, {row['year']})")

tops = [list(t) for t in rankings.values()]
print(f"\nТоп-5 cosine == dot: {tops[0] == tops[1]}")
print(f"Топ-5 cosine == L2:  {tops[0] == tops[2]}")
print(f"Макс. |cosine - dot| по всіх документах: {np.abs(cosine - dot).max():.2e}")
print(f"Макс. |L2^2 - (2 - 2*cosine)| по всіх документах: {np.abs(l2 ** 2 - (2 - 2 * cosine)).max():.2e}")

pc_top = [paper_index(m.id) for m in search(metric_query)]
print(f"Топ-5 Pinecone (metric=cosine) == локальний cosine: {pc_top == tops[0]}")


print("\n" + "#" * 80)
print("# 4. Ті самі метрики без нормалізації (500 випадкових статей)")
print("#" * 80)

sample = df.sample(500, random_state=42)
raw_docs = model.encode(
    (sample["title"] + " [SEP] " + sample["abstract"]).tolist(),
    batch_size=64,
    normalize_embeddings=False,
    convert_to_numpy=True,
)
raw_q = model.encode(metric_query, normalize_embeddings=False, convert_to_numpy=True)
raw_norms = np.linalg.norm(raw_docs, axis=1)
print(f"Норми ненормалізованих векторів: min={raw_norms.min():.2f}, max={raw_norms.max():.2f}, "
      f"mean={raw_norms.mean():.2f}; норма запиту {np.linalg.norm(raw_q):.2f}")

raw_rankings = {
    "cosine": np.argsort(-(raw_docs @ raw_q / (raw_norms * np.linalg.norm(raw_q))))[:TOP_K],
    "dot": np.argsort(-(raw_docs @ raw_q))[:TOP_K],
    "L2": np.argsort(np.linalg.norm(raw_docs - raw_q, axis=1))[:TOP_K],
}
for name, top in raw_rankings.items():
    print(f"\n--- {name} (raw) ---")
    for rank, i in enumerate(top, 1):
        row = sample.iloc[i]
        print(f"{rank}. [норма {raw_norms[i]:.2f}] {row['title'][:90]}  ({row['category']})")

base = set(raw_rankings["cosine"])
print(f"\nСпільних з cosine у топ-5: dot = {len(base & set(raw_rankings['dot']))}, "
      f"L2 = {len(base & set(raw_rankings['L2']))}")
