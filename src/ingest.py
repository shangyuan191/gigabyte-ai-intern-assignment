import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[1]

SPEC_PATH = ROOT_DIR / "data" / "aorus_master_16_am6h_specs.json"
CHUNKS_PATH = ROOT_DIR / "data" / "chunks.json"
EMBEDDINGS_PATH = ROOT_DIR / "data" / "embeddings.npy"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"


def build_chunk_text(item: dict) -> str:
    """
    Convert one structured key-value spec item into retrieval-oriented text.

    multilingual-e5 models work better when the text is explicit and semantic.
    """
    return (
        f"Product: GIGABYTE AORUS MASTER 16 AM6H\n"
        f"Section: {item['section']}\n"
        f"Key: {item['key']}\n"
        f"Specification: {item['value']}\n"
        f"Source: {item['source']}"
    )


def load_specs(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Spec file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        specs = json.load(f)

    if not isinstance(specs, list):
        raise ValueError("Spec file must contain a JSON list.")

    required_keys = {"section", "key", "value", "source"}

    for idx, item in enumerate(specs):
        missing_keys = required_keys - set(item.keys())
        if missing_keys:
            raise ValueError(f"Item {idx} is missing keys: {missing_keys}")

    return specs


def main() -> None:
    print("[Ingest] Loading structured product specs...")
    specs = load_specs(SPEC_PATH)

    print(f"[Ingest] Loaded {len(specs)} spec records.")

    chunks = []
    for idx, item in enumerate(specs):
        chunk = {
            "id": idx,
            "section": item["section"],
            "key": item["key"],
            "value": item["value"],
            "source": item["source"],
            "chunk_text": build_chunk_text(item),
        }
        chunks.append(chunk)

    chunk_texts = [f"passage: {chunk['chunk_text']}" for chunk in chunks]

    print(f"[Ingest] Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("[Ingest] Encoding chunks...")
    embeddings = model.encode(
        chunk_texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    print(f"[Ingest] Embedding shape: {embeddings.shape}")

    print(f"[Ingest] Saving chunks to: {CHUNKS_PATH}")
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"[Ingest] Saving embeddings to: {EMBEDDINGS_PATH}")
    np.save(EMBEDDINGS_PATH, embeddings)

    print("[Ingest] Done.")


if __name__ == "__main__":
    main()