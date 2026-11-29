import os
import math
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

SHOW = 5
RRF_K = 60
QUERIES = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


corpus = (df["title"] + " " + df["abstract"]).tolist()
bm25 = BM25Okapi([tokenize(doc) for doc in corpus])
print(f"BM25-індекс побудовано: {len(corpus)} документів")


def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    scores = bm25.get_scores(tokenize(query))
    top = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    q = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
    matches = index.query(vector=q.tolist(), top_k=top_k).matches
    return [(int(m.id.split("_")[1]), float(m.score)) for m in matches]


def rrf(rankings: list[list[int]], k: int = RRF_K, top_k: int = TOP_K) -> list[tuple[int, float]]:
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]


def hybrid_search(query: str, k: int = RRF_K, top_k: int = TOP_K):
    bm = bm25_search(query)
    vec = vector_search(query)
    fused = rrf([[d for d, _ in bm], [d for d, _ in vec]], k=k, top_k=top_k)
    return bm, vec, fused


def describe(doc: int) -> str:
    row = df.iloc[doc]
    return f"{row['title'][:85]}  ({row['category']}, {row['year']})"


summary = []
for query in QUERIES:
    bm, vec, fused = hybrid_search(query)
    bm_rank = {d: r for r, (d, _) in enumerate(bm, 1)}
    vec_rank = {d: r for r, (d, _) in enumerate(vec, 1)}

    print(f"\n{'=' * 90}\nЗапит: {query!r}\n{'=' * 90}")

    print(f"\n--- BM25 (топ-{SHOW}) ---")
    if not bm:
        print("  (жоден термін запиту не знайдено)")
    for r, (d, s) in enumerate(bm[:SHOW], 1):
        print(f"{r}. [{s:6.2f}] {describe(d)}")

    print(f"\n--- Векторний, Pinecone (топ-{SHOW}) ---")
    for r, (d, s) in enumerate(vec[:SHOW], 1):
        print(f"{r}. [{s:.4f}] {describe(d)}")

    print(f"\n--- Гібридний RRF, k={RRF_K} (топ-{SHOW}) ---")
    for r, (d, s) in enumerate(fused[:SHOW], 1):
        src = f"BM25 #{bm_rank.get(d, '-')}, vec #{vec_rank.get(d, '-')}"
        print(f"{r}. [RRF {s:.5f}] {describe(d)}  [{src}]")

    top_bm = {d for d, _ in bm[:SHOW]}
    top_vec = {d for d, _ in vec[:SHOW]}
    new_docs = [d for d, _ in fused[:SHOW] if d not in top_bm and d not in top_vec]
    print(f"\nДокументів у топ-5 RRF, яких немає в топ-5 жодного методу: {len(new_docs)}")
    for d in new_docs:
        print(f"  - {describe(d)}  [BM25 #{bm_rank.get(d, '-')}, vec #{vec_rank.get(d, '-')}]")

    fused_k1 = rrf([[d for d, _ in bm], [d for d, _ in vec]], k=1, top_k=SHOW)
    print(f"\n--- RRF k=1 vs k={RRF_K} (топ-{SHOW}) ---")
    for r, ((d60, s60), (d1, s1)) in enumerate(zip(fused[:SHOW], fused_k1), 1):
        print(f"{r}. k=60: [{s60:.4f}] {df.iloc[d60]['title'][:45]:45s} | k=1: [{s1:.4f}] {df.iloc[d1]['title'][:45]}")
    same = [d for d, _ in fused[:SHOW]] == [d for d, _ in fused_k1]
    print(f"Порядок однаковий: {same}")

    summary.append((query, bm[:SHOW], vec[:SHOW], fused[:SHOW]))


print(f"\n{'=' * 90}\nЗведення: топ-1 кожного методу\n{'=' * 90}")
for query, bm, vec, fused in summary:
    print(f"\n{query!r}")
    print(f"  BM25:   {describe(bm[0][0]) if bm else '-'}")
    print(f"  Vector: {describe(vec[0][0])}")
    print(f"  RRF:    {describe(fused[0][0])}")
