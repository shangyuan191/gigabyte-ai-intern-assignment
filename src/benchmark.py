import csv
import json
import time
from pathlib import Path

import requests

from retrieve import retrieve
from generate import build_context, SYSTEM_PROMPT


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT_DIR / "data" / "benchmark_results.csv"

LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"


BENCHMARK_QUESTIONS = [
    "Does this laptop support Thunderbolt 5?",
    "這台筆電支援 Thunderbolt 5 嗎？",
    "What GPU does this laptop use?",
    "這台筆電的螢幕更新率是多少？",
    "Does this laptop support Wi-Fi 7?",
    "這台筆電有幾個記憶體插槽？",
    "What is the maximum memory capacity?",
    "這台筆電支援幾個 SSD 插槽？",
]


def run_generation(question: str, context: str) -> dict:
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.strip()},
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
    answer_parts = []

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
                answer_parts.append(token)

    end_time = time.time()

    total_time = end_time - start_time
    ttft = first_token_time - start_time if first_token_time else None
    tps = token_count / total_time if total_time > 0 else 0.0

    return {
        "answer": "".join(answer_parts).strip(),
        "ttft": ttft,
        "total_time": total_time,
        "output_tokens": token_count,
        "tps": tps,
    }


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for idx, question in enumerate(BENCHMARK_QUESTIONS, start=1):
        print(f"\n[{idx}/{len(BENCHMARK_QUESTIONS)}] {question}")

        retrieved_chunks = retrieve(question, top_k=5)
        context = build_context(retrieved_chunks)

        result = run_generation(question, context)

        top1 = retrieved_chunks[0]

        row = {
            "question": question,
            "top1_section": top1["section"],
            "top1_key": top1["key"],
            "top1_score": f"{top1['score']:.4f}",
            "answer": result["answer"],
            "ttft_sec": f"{result['ttft']:.3f}" if result["ttft"] is not None else "N/A",
            "total_time_sec": f"{result['total_time']:.3f}",
            "output_tokens": result["output_tokens"],
            "tps_tokens_per_sec": f"{result['tps']:.2f}",
        }

        rows.append(row)

        print("\nRetrieved Ranking:")

        for item in retrieved_chunks:
            print(
                f"Top{item['rank']} | "
                f"Score={item['score']:.4f} | "
                f"{item['section']} | "
                f"{item['key']}"
            )

        print()
        print(f"Answer: {row['answer']}")
        print(
            f"TTFT: {row['ttft_sec']} sec | "
            f"Total Time: {row['total_time_sec']} sec | "
            f"Output Tokens: {row['output_tokens']} tokens | "
            f"TPS: {row['tps_tokens_per_sec']} tokens/sec"
        )

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question",
                "top1_section",
                "top1_key",
                "top1_score",
                "answer",
                "ttft_sec",
                "total_time_sec",
                "output_tokens",
                "tps_tokens_per_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    valid_ttft = [
        float(row["ttft_sec"])
        for row in rows
        if row["ttft_sec"] != "N/A"
    ]

    total_times = [
        float(row["total_time_sec"])
        for row in rows
    ]

    output_tokens = [
        int(row["output_tokens"])
        for row in rows
    ]

    tps_values = [
        float(row["tps_tokens_per_sec"])
        for row in rows
    ]

    avg_ttft = sum(valid_ttft) / len(valid_ttft) if valid_ttft else 0.0
    avg_total_time = sum(total_times) / len(total_times)
    avg_output_tokens = sum(output_tokens) / len(output_tokens)
    avg_tps = sum(tps_values) / len(tps_values)

    print("\n" + "=" * 80)
    print("Benchmark Summary")
    print("=" * 80)
    print(f"Total Questions: {len(rows)} questions")
    print(f"Average TTFT: {avg_ttft:.3f} sec")
    print(f"Average Total Time: {avg_total_time:.3f} sec")
    print(f"Average Output Tokens: {avg_output_tokens:.2f} tokens")
    print(f"Average TPS: {avg_tps:.2f} tokens/sec")
    print(f"Benchmark CSV saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()