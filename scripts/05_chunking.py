import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

N_PAPERS = 30
CHUNK_SIZE = 60
OVERLAP = 15
MAX_WORDS = 60
BATCH_SIZE = 100
TOP_K = 5
INDEXES = {"fixed": "arxiv-chunks-fixed", "semantic": "arxiv-chunks-semantic"}
QUERIES = [
    "machine learning classification of landforms in Mars surface images",
    "thermal component in the spectrum of a gamma-ray burst",
    "recognizing facial expressions and emotions in videos recorded in the wild",
    "padding oracle attack on RSA encryption",
]

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]


def fixed_size_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def semantic_chunks(text: str, max_words: int = MAX_WORDS) -> list[str]:
    chunks, current, current_len = [], [], 0
    for sentence in split_sentences(text):
        n = len(sentence.split())
        if current and current_len + n > max_words:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def ends_mid_sentence(chunk: str) -> bool:
    return not chunk.rstrip().endswith((".", "!", "?"))


def starts_mid_sentence(chunk: str, full_text: str) -> bool:
    pos = full_text.find(chunk[:40])
    if pos <= 0:
        return False
    before = full_text[:pos].rstrip()
    return not before.endswith((".", "!", "?"))


def sentence_coverage(text: str, size: int, overlap: int) -> float:
    words = text.split()
    spans, pos = [], 0
    for s in split_sentences(text):
        n = len(s.split())
        spans.append((pos, pos + n))
        pos += n
    step = size - overlap
    windows = []
    for start in range(0, len(words), step):
        windows.append((start, start + size))
        if start + size >= len(words):
            break
    whole = sum(any(ws <= s and e <= we for ws, we in windows) for s, e in spans)
    return whole / len(spans)


def recreate_index(name: str):
    if pc.has_index(name):
        pc.delete_index(name)
    pc.create_index(
        name=name,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(name).status["ready"]:
        time.sleep(2)
    return pc.Index(name)


print("#" * 80)
print("# 0. Довжина текстів у токенах (title [SEP] abstract)")
print("#" * 80)
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()
token_lens = np.array([len(ids) for ids in model.tokenizer(texts)["input_ids"]])
print(f"max_seq_length моделі: {model.max_seq_length}")
print(f"Токенів: median={int(np.median(token_lens))}, p99={int(np.percentile(token_lens, 99))}, max={token_lens.max()}")
print(f"Текстів довших за {model.max_seq_length} токенів: {(token_lens > model.max_seq_length).sum()} із {len(texts)}")


print("\n" + "#" * 80)
print(f"# 1. {N_PAPERS} статей із найдовшими анотаціями")
print("#" * 80)
df["n_words"] = df["abstract"].str.split().str.len()
papers = df.nlargest(N_PAPERS, "n_words")
print(f"Довжина анотацій: {papers['n_words'].min()}-{papers['n_words'].max()} слів, "
      f"разом {papers['n_words'].sum()} слів")


print("\n" + "#" * 80)
print("# 2. Розбиття на чанки")
print("#" * 80)
chunk_records = {"fixed": [], "semantic": []}
for idx, row in papers.iterrows():
    for strategy, chunker in [("fixed", fixed_size_chunks), ("semantic", semantic_chunks)]:
        chunks = chunker(row["abstract"])
        for n, chunk in enumerate(chunks):
            chunk_records[strategy].append({
                "id": f"paper_{idx}_chunk_{n}",
                "text": chunk,
                "metadata": {
                    "arxiv_id": row["id"],
                    "title": row["title"],
                    "chunk_text": chunk,
                    "chunk_number": n,
                    "total_chunks": len(chunks),
                    "year": int(row["year"]),
                    "category": row["category"],
                },
                "cut_end": ends_mid_sentence(chunk),
                "cut_start": starts_mid_sentence(chunk, row["abstract"]),
            })

print(f"Параметри: fixed size={CHUNK_SIZE} слів, overlap={OVERLAP}; semantic max_words={MAX_WORDS}")
for strategy, records in chunk_records.items():
    lens = np.array([len(r["text"].split()) for r in records])
    cut_end = sum(r["cut_end"] for r in records)
    cut_start = sum(r["cut_start"] for r in records)
    print(f"\n{strategy}: {len(records)} чанків, {len(records) / N_PAPERS:.1f} на статтю, "
          f"слів у чанку: min={lens.min()}, mean={lens.mean():.1f}, max={lens.max()}")
    print(f"  обрізане речення в кінці чанка: {cut_end} ({cut_end / len(records):.0%})")
    print(f"  чанк починається посеред речення: {cut_start} ({cut_start / len(records):.0%})")

example_idx = papers.index[0]
for strategy in ["fixed", "semantic"]:
    print(f"\nПриклад ({strategy}), стаття «{papers.loc[example_idx, 'title']}»:")
    for r in chunk_records[strategy]:
        if r["id"].startswith(f"paper_{example_idx}_chunk_") and r["metadata"]["chunk_number"] < 3:
            t = r["text"]
            print(f"  [{r['metadata']['chunk_number']}] {t[:90]} ... {t[-70:]}")


print("\n" + "#" * 80)
print("# 3. Вплив overlap (fixed, size=60) на кількість чанків і покриття")
print("#" * 80)
total_words = papers["n_words"].sum()
print(f"{'overlap':>8} {'чанків':>7} {'слів у чанках':>14} {'надлишок':>9} {'речень цілком в одному чанку':>30}")
for ov in [0, 10, 15, 20, 30, 40]:
    chunks = [c for t in papers["abstract"] for c in fixed_size_chunks(t, CHUNK_SIZE, ov)]
    words_in_chunks = sum(len(c.split()) for c in chunks)
    coverage = np.mean([sentence_coverage(t, CHUNK_SIZE, ov) for t in papers["abstract"]])
    print(f"{ov:>8} {len(chunks):>7} {words_in_chunks:>14} {words_in_chunks / total_words:>8.2f}x {coverage:>29.0%}")


print("\n" + "#" * 80)
print("# 4. Ембеддинги і завантаження в Pinecone")
print("#" * 80)
indexes = {}
for strategy, name in INDEXES.items():
    records = chunk_records[strategy]
    embeddings = model.encode(
        [r["text"] for r in records],
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    index = recreate_index(name)
    for start in tqdm(range(0, len(records), BATCH_SIZE), desc=f"Завантаження {name}"):
        batch = [
            {"id": r["id"], "values": embeddings[start + j].tolist(), "metadata": r["metadata"]}
            for j, r in enumerate(records[start:start + BATCH_SIZE])
        ]
        index.upsert(vectors=batch)
    for _ in range(60):
        count = index.describe_index_stats().total_vector_count
        if count >= len(records):
            break
        time.sleep(2)
    print(f"{name}: {count} векторів")
    indexes[strategy] = index


def search_chunks(query: str, strategy: str, top_k: int = TOP_K) -> list:
    q = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
    return indexes[strategy].query(vector=q.tolist(), top_k=top_k, include_metadata=True).matches


print("\n" + "#" * 80)
print("# 5. Пошук по чанках")
print("#" * 80)
for query in QUERIES:
    print(f"\n{'=' * 80}\nЗапит: {query!r}")
    for strategy in INDEXES:
        print(f"\n--- {strategy} ---")
        matches = search_chunks(query, strategy)
        for rank, m in enumerate(matches, 1):
            md = m.metadata
            print(f"{rank}. [{m.score:.4f}] {md['title'][:80]}  "
                  f"(чанк {int(md['chunk_number']) + 1}/{int(md['total_chunks'])})")
            print(f"   {md['chunk_text'][:160]}...")
        titles = [m.metadata["title"] for m in matches]
        print(f"   унікальних статей у топ-5: {len(set(titles))}")
