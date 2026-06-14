import json
import sys
import time

import requests

from retrieve import retrieve

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"


SYSTEM_PROMPT = """
You are a helpful GIGABYTE laptop product assistant.

The target product is GIGABYTE AORUS MASTER 16 AM6H.

Answer the user's question using ONLY the provided product specification context.

Rules:
1. If the answer is clearly found in the context, answer concisely and factually.
2. If the answer is not found in the context, say the specification does not mention it.
3. Support both Traditional Chinese and English.
4. Do not hallucinate extra product features.
5. Keep the answer short unless the user asks for details.
6. Preserve technical terms exactly as written in the context.
7. Do not translate technical component names such as slot, M.2, PCIe, Thunderbolt, USB4, DisplayPort, HDMI, Wi-Fi, and SSD.
8. Do not infer, rewrite, or convert specification values.
9. If multiple retrieved contexts contain different information, prefer the context whose Section directly matches the user's question.
10. For display-related questions, prefer the Display section.
11. For storage-related questions, prefer the Storage section.
12. Before answering, identify the exact phrase in the context that contains the answer.
13. For numeric values such as Hz, GB, W, ports, slots, and resolution, copy the value exactly from the context.
14. Do not output any numeric value that does not appear in the context.
"""


def build_context(chunks: list[dict]) -> str:
    parts = []

    for item in chunks:
        parts.append(
            f"[{item['rank']}]\n"
            f"Section: {item['section']}\n"
            f"Key: {item['key']}\n"
            f"Value: {item['value']}\n"
            f"Source: {item['source']}\n"
            f"Score: {item['score']:.4f}"
        )

    return "\n\n".join(parts)


def stream_answer(question: str, context: str) -> None:
    payload = {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT.strip(),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question:\n{question}\n\n"
                    "Instruction:\n"
                    "Answer directly. Use exact values and technical terms from the context. "
                    "Do not translate M.2 slot, PCIe, SSD, Thunderbolt, USB4, DisplayPort, HDMI, Wi-Fi."
                ),
            },
        ],
        "temperature": 0.1,
        "top_p": 0.9,
        "max_tokens": 256,
        "stream": True,
    }

    start_time = time.time()
    first_token_time = None
    token_count = 0

    print("\nAnswer:")
    print("=" * 80)

    with requests.post(
        LLAMA_SERVER_URL,
        json=payload,
        stream=True,
        timeout=120,
    ) as response:
        response.raise_for_status()

        for raw_line in response.iter_lines(decode_unicode=False):
            if not raw_line:
                continue

            line = raw_line.decode("utf-8", errors="replace")
            if not line:
                continue

            if not line.startswith("data: "):
                continue

            data = line[len("data: "):]

            if data == "[DONE]":
                break

            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue

            delta = event["choices"][0].get("delta", {})
            token = delta.get("content", "")

            if token:
                if first_token_time is None:
                    first_token_time = time.time()

                token_count += 1
                print(token, end="", flush=True)

    end_time = time.time()

    print("\n" + "=" * 80)

    ttft = first_token_time - start_time if first_token_time else None
    total_time = end_time - start_time
    tps = token_count / total_time if total_time > 0 else 0.0

    print("\nMetrics:")
    print(f"TTFT: {ttft:.3f} sec" if ttft is not None else "TTFT: N/A")
    print(f"Total Time: {total_time:.3f} sec")
    print(f"Output Tokens: {token_count}")
    print(f"TPS: {tps:.2f} tokens/sec")


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: uv run python src\\generate.py "Does this laptop support Thunderbolt 5?"')
        raise SystemExit(1)

    question = " ".join(sys.argv[1:])

    retrieved_chunks = retrieve(question, top_k=5)
    context = build_context(retrieved_chunks)

    print("\nRetrieved Context:")
    print("=" * 80)
    for item in retrieved_chunks:
        print(f"Rank {item['rank']} | Score: {item['score']:.4f} | {item['section']} | {item['key']}")

    stream_answer(question, context)


if __name__ == "__main__":
    main()