import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[1]

CHUNKS_PATH = ROOT_DIR / "data" / "chunks.json"
EMBEDDINGS_PATH = ROOT_DIR / "data" / "embeddings.npy"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

def expand_query(query: str) -> str:
    expansions = []

    if any(term in query for term in ["螢幕", "顯示器", "更新率", "刷新率"]):
        expansions.append("display refresh rate screen panel Hz")

    if any(term in query for term in ["記憶體", "內存", "RAM"]):
        expansions.append("memory RAM capacity slots")

    if any(term in query for term in ["儲存", "硬碟", "SSD"]):
        expansions.append("storage SSD M.2 slot PCIe")

    if any(term in query for term in ["顯示卡", "顯示晶片", "GPU"]):
        expansions.append("GPU graphics NVIDIA GeForce RTX")

    if any(term in query for term in ["無線", "Wi-Fi", "wifi", "網路"]):
        expansions.append("connectivity Wi-Fi Bluetooth LAN")

    if any(term in query for term in ["連接埠", "接口", "Thunderbolt", "USB", "HDMI"]):
        expansions.append("ports USB Type-C Thunderbolt HDMI DisplayPort")

    if not expansions:
        return query

    return query + " " + " ".join(expansions)


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}. Run ingest.py first.")

    with path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not isinstance(chunks, list):
        raise ValueError("chunks.json must contain a JSON list.")

    return chunks


def load_embeddings(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {path}. Run ingest.py first.")

    embeddings = np.load(path)

    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D array, got shape {embeddings.shape}")

    return embeddings.astype(np.float32)


def embed_query(query: str, model: SentenceTransformer) -> np.ndarray:
    query_text = f"query: {query}"
    embedding = model.encode(
        [query_text],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embedding[0], dtype=np.float32)


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    chunks = load_chunks(CHUNKS_PATH)
    embeddings = load_embeddings(EMBEDDINGS_PATH)

    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"Chunk count and embedding count mismatch: "
            f"{len(chunks)} chunks vs {embeddings.shape[0]} embeddings"
        )

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    expanded_query = expand_query(query)
    query_embedding = embed_query(expanded_query, model)

    # embeddings and query_embedding are already L2-normalized,
    # so dot product is equivalent to cosine similarity.
    semantic_scores = embeddings @ query_embedding
    keyword_scores = np.zeros_like(semantic_scores)

    stopwords = {
        "does", "this", "laptop", "support", "supports",
        "what", "which", "with", "have", "has", "the", "and", "for"
    }

    query_lower = query.lower()
    tokens = query_lower.replace("?", " ").replace("？", " ").split()

    for idx, chunk in enumerate(chunks):
        searchable_text = (
            chunk["section"] + " " +
            chunk["key"] + " " +
            chunk["value"] + " " +
            chunk["chunk_text"]
        ).lower()

        for token in tokens:
            if len(token) >= 3 and token not in stopwords and token in searchable_text:
                keyword_scores[idx] += 0.12

    scores = semantic_scores + keyword_scores

    top_k = min(top_k, len(chunks))
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(ranked_indices, start=1):
        item = dict(chunks[int(idx)])
        item["rank"] = rank
        item["score"] = float(scores[int(idx)])
        results.append(item)

    return results


def print_results(query: str, results: list[dict]) -> None:
    print(f"\nQuery: {query}")
    print("=" * 80)

    for item in results:
        print(f"\nRank {item['rank']} | Score: {item['score']:.4f}")
        print(f"Section: {item['section']}")
        print(f"Key: {item['key']}")
        print(f"Value: {item['value']}")
        print(f"Source: {item['source']}")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage:")
        print('  uv run python src\\retrieve.py "這台筆電的 GPU 是什麼？"')
        raise SystemExit(1)

    query = " ".join(sys.argv[1:])
    results = retrieve(query, top_k=3)
    print_results(query, results)


if __name__ == "__main__":
    main()