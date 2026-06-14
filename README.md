# GIGABYTE AI Intern Assignment

## Consumer Laptop AI Assistant

A lightweight Retrieval-Augmented Generation (RAG) system for answering product specification questions about the **GIGABYTE AORUS MASTER 16 AM6H** laptop.

The system is designed under a strict **4GB VRAM constraint** and implements the complete RAG pipeline using **pure Python**, without relying on high-level frameworks such as LangChain or LlamaIndex.

---

# Assignment Requirements Mapping

| Requirement                 | Implementation |
| --------------------------- | -------------- |
| Pure Python RAG             | ✅ Implemented  |
| No LangChain                | ✅              |
| No LlamaIndex               | ✅              |
| uv Environment Management   | ✅              |
| llama.cpp / vLLM            | ✅ llama.cpp    |
| Traditional Chinese Support | ✅              |
| English Support             | ✅              |
| Streaming Output            | ✅              |
| TTFT Measurement            | ✅              |
| TPS Measurement             | ✅              |
| 4GB VRAM Compatible         | ✅              |

---

# System Architecture

```text
HTML Specification Page
          │
          ▼
    HTML Parser
          │
          ▼
 Structured Key-Value Data
          │
          ▼
      Chunking
          │
          ▼
 Multilingual Embedding
          │
          ▼
    Vector Index
          │
          ▼
 Query Expansion
          │
          ▼
 Hybrid Retrieval
(Vector Similarity + Keyword Boost)
          │
          ▼
 Retrieved Context
          │
          ▼
 llama.cpp Server
          │
          ▼
 Streaming Answer
```

---

# Dataset

Target product:

```text
GIGABYTE AORUS MASTER 16 AM6H
```

The product specification webpage is parsed into structured key-value chunks.

Example:

```json
{
  "section": "Display",
  "key": "display",
  "value": "16-inch OLED 2560x1600 240Hz"
}
```

The parser preserves:

* Section hierarchy
* Key names
* Numerical values
* Technical terminology

This design reduces hallucination risk because the generation model receives concise and structured product facts.

---

# RAG Pipeline

## 1. Data Ingestion

Implemented in:

```text
src/ingest.py
```

Responsibilities:

* Parse HTML specification data
* Extract structured key-value pairs
* Generate JSON chunks
* Generate embeddings
* Save the vector matrix

Outputs:

```text
data/chunks.json
data/embeddings.npy
```

---

## 2. Retrieval

Implemented in:

```text
src/retrieve.py
```

Main API:

```python
retrieve(query, top_k=5)
```

Embedding model:

```text
intfloat/multilingual-e5-small
```

Reasons for using this embedding model:

* Lightweight
* Multilingual
* Good Traditional Chinese and English retrieval quality
* Suitable for a resource-limited consumer laptop environment

---

## 3. Hybrid Retrieval

The retrieval score combines semantic similarity and keyword boosting:

```text
Hybrid Score = Embedding Similarity + Keyword Boost
```

This improves retrieval reliability for specification questions involving exact terms such as:

* Thunderbolt 5
* Wi-Fi 7
* PCIe
* M.2
* SSD
* SO-DIMM
* 240Hz

Because the final score includes keyword boosting, the score may be slightly larger than 1.0.

---

## 4. Query Expansion

Query expansion is used to improve bilingual retrieval quality.

Example:

```text
螢幕更新率
→
display refresh rate screen panel Hz
```

This improves Chinese-English alignment without hard-coding final answers.

The system remains retrieval-based rather than rule-based.

---

## 5. Generation

Implemented in:

```text
src/generate.py
```

Inference engine:

```text
llama.cpp server
```

Model:

```text
Qwen2.5-3B-Instruct Q4_K_M GGUF
```

Generation is grounded only on retrieved context.

The system prompt enforces:

* Use only the provided context
* Preserve technical terms
* Preserve numerical values exactly
* Do not hallucinate specifications
* Prefer the most relevant retrieved section
* Copy exact specification phrases when possible

---

# Model Selection
## Hardware Constraint Consideration

The assignment requires deployment under a 4GB VRAM constraint.

To satisfy this requirement, the system uses:

- Quantized GGUF model
- Q4_K_M quantization
- llama.cpp inference backend

This configuration provides a practical balance between:

- Memory consumption
- Bilingual QA quality
- Inference latency

while remaining deployable on consumer-grade GPUs.


## Why Qwen2.5-3B-Instruct Q4_K_M?

The assignment requires the system to run under a **4GB VRAM** constraint.

Selected model:

```text
Qwen2.5-3B-Instruct Q4_K_M GGUF
```

Reasons:

* Fits within 4GB VRAM using quantization
* Stronger bilingual capability than smaller 0.5B / 1.5B models
* Good instruction-following ability
* Compatible with llama.cpp server
* Suitable for local deployment on consumer GPU hardware

Model comparison:

| Model             | Suitability                                                  |
| ----------------- | ------------------------------------------------------------ |
| Qwen2.5-0.5B      | Very lightweight but weaker generation quality               |
| Qwen2.5-1.5B      | Lightweight but less reliable for bilingual QA               |
| Qwen2.5-3B Q4_K_M | Best balance between quality and 4GB VRAM constraint         |
| 7B models         | Higher quality but not suitable for the 4GB VRAM requirement |

---
# Prerequisites

This project requires:

- Python 3.11+
- uv
- llama.cpp

## Install uv

```bash
pip install uv
```

## Install llama.cpp (Windows)

```powershell
winget install llama.cpp
```

Verify installation:

```bash
python --version
uv --version
llama-server --help
```

This project was tested with a recent version of llama.cpp that supports the `-hf` option for directly downloading GGUF models from Hugging Face.


# Environment Setup


## Install Dependencies

```bash
uv sync
```

---

# Start llama.cpp Server

```bash
llama-server \
  -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M \
  --host 127.0.0.1 \
  --port 8080
```

On Windows PowerShell:

```powershell
llama-server `
  -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M `
  --host 127.0.0.1 `
  --port 8080
```

---

# Build Index

```bash
uv run python src/ingest.py
```

Expected outputs:

```text
data/chunks.json
data/embeddings.npy
```

---

# Run Retrieval

```bash
uv run python src/retrieve.py "Does this laptop support Thunderbolt 5?"
```

---

# Run Generation

```bash
uv run python src/generate.py "Does this laptop support Thunderbolt 5?"
```

---

# Run Benchmark

```bash
uv run python src/benchmark.py
```

Benchmark results are saved to:

```text
data/benchmark_results.csv
```

---

# System Evaluation

## Benchmark Questions

| ID | Question                                | Language            |
| -- | --------------------------------------- | ------------------- |
| 1  | Does this laptop support Thunderbolt 5? | English             |
| 2  | 這台筆電支援 Thunderbolt 5 嗎？                 | Traditional Chinese |
| 3  | What GPU does this laptop use?          | English             |
| 4  | 這台筆電的螢幕更新率是多少？                          | Traditional Chinese |
| 5  | Does this laptop support Wi-Fi 7?       | English             |
| 6  | 這台筆電有幾個記憶體插槽？                           | Traditional Chinese |
| 7  | What is the maximum memory capacity?    | English             |
| 8  | 這台筆電支援幾個 SSD 插槽？                        | Traditional Chinese |

---

## Benchmark Summary

Two benchmark scenarios were evaluated:

1. Warm Run: repeated execution after the llama.cpp server and retrieval pipeline were already initialized.
2. Cold Run: execution from a freshly cloned repository following the README setup procedure.

| Metric | Warm Run | Cold Run |
|----------|----------|----------|
| Total Questions | 8 | 8 |
| Top-1 Retrieval Accuracy | 100% | 100% |
| QA Accuracy | 100% | 100% |
| Average TTFT | 0.290 sec | 2.287 sec |
| Average Total Time | 0.542 sec | 2.526 sec |
| Average Output Tokens | 12.12 tokens | 12.12 tokens |
| Average TPS | 21.25 tokens/sec | 6.80 tokens/sec |

The warm run reflects steady-state serving performance, while the cold run includes initialization overhead and represents a first-time user experience.

---

## Detailed Benchmark Results

| ID | Top-1 Retrieved Section | Answer                                          | TTFT      | Total Time | Output Tokens | TPS              |
| -- | ----------------------- | ----------------------------------------------- | --------- | ---------- | ------------- | ---------------- |
| 1  | Ports                   | Yes, it supports Thunderbolt 5.                 | 0.216 sec | 0.408 sec  | 9 tokens      | 22.05 tokens/sec |
| 2  | Ports                   | 是的，這台筆電支援 Thunderbolt 5。                        | 0.341 sec | 0.615 sec  | 13 tokens     | 21.13 tokens/sec |
| 3  | GPU                     | NVIDIA GeForce RTX 5090 Laptop GPU              | 0.288 sec | 0.539 sec  | 12 tokens     | 22.25 tokens/sec |
| 4  | Display                 | 240Hz                                           | 0.304 sec | 0.391 sec  | 4 tokens      | 10.22 tokens/sec |
| 5  | Connectivity            | Yes, it supports Wi-Fi 7 using 802.11be 2x2.    | 0.299 sec | 0.741 sec  | 22 tokens     | 29.69 tokens/sec |
| 6  | Memory                  | 2 SO-DIMM sockets                               | 0.307 sec | 0.437 sec  | 6 tokens      | 13.72 tokens/sec |
| 7  | Memory                  | 64GB DDR5 5600MHz                               | 0.223 sec | 0.455 sec  | 11 tokens     | 24.15 tokens/sec |
| 8  | Storage                 | 1 PCIe Gen5 M.2 slot and 1 PCIe Gen4x4 M.2 slot | 0.342 sec | 0.748 sec  | 20 tokens     | 26.75 tokens/sec |

---

# Qualitative Analysis

The benchmark shows that the system can correctly answer both English and Traditional Chinese specification questions.

Key observations:

1. **Structured key-value parsing improves grounding**

   Product specifications are stored as concise chunks, which helps the model copy exact values such as `240Hz`, `64GB DDR5 5600MHz`, and `2 SO-DIMM sockets`.

2. **Hybrid retrieval improves exact technical matching**

   Specification questions often contain exact product terms. Combining vector similarity with keyword boosting improves retrieval quality for terms such as `Thunderbolt 5`, `Wi-Fi 7`, `PCIe`, and `M.2`.

3. **Query expansion improves bilingual retrieval**

   Chinese questions such as `螢幕更新率` can retrieve English-heavy specification chunks by expanding the query with related English terms such as `display`, `refresh rate`, and `Hz`.

4. **Prompt constraints reduce hallucination**

   The generation prompt explicitly requires the model to use only retrieved context and preserve numerical values. This helps avoid incorrect values or mistranslated technical terms.

---

# Latency Metrics

The benchmark measures streaming generation performance.

Definitions:

| Metric | Meaning | Unit |
|----------|----------|----------|
| TTFT | Time To First Token | seconds |
| Total Time | Total generation time | seconds |
| Output Tokens | Number of streamed output chunks/tokens | tokens |
| TPS | Tokens Per Second | tokens/sec |

Observed latency:

### Warm Run

```text
Average TTFT: 0.290 sec
Average Total Time: 0.542 sec
Average Output Tokens: 12.12 tokens
Average TPS: 21.25 tokens/sec
```

### Cold Run

```text
Average TTFT: 2.287 sec
Average Total Time: 2.526 sec
Average Output Tokens: 12.12 tokens
Average TPS: 6.80 tokens/sec
```

Latency may vary depending on:

- llama.cpp server warm-up status
- CPU/GPU utilization
- operating system scheduling
- background processes

The warm run represents steady-state inference performance, while the cold run reflects the first execution after environment setup.

---

# Limitations

* Evaluated on a single product model
* Benchmark set is intentionally small
* Retrieval corpus is limited to product specifications
* No cross-encoder reranker is used
* Output token count is measured from streamed response chunks

---

# Future Improvements

Potential improvements include:

* Add more benchmark questions
* Add cross-encoder reranking
* Add retrieval result caching
* Add multi-product support
* Add automatic answer correctness checking
* Add fallback behavior when retrieved context is insufficient

---

# Conclusion

This project demonstrates a complete lightweight RAG-based laptop specification QA system under a strict **4GB VRAM** constraint.

The system satisfies the assignment requirements:

* Pure Python RAG core logic
* No LangChain
* No LlamaIndex
* uv environment management
* llama.cpp inference engine
* Traditional Chinese and English QA support
* Streaming output
* TTFT and TPS measurement
* 4GB VRAM-compatible quantized SLM deployment

Final benchmark results:

```text
Top-1 Retrieval Accuracy: 100%
QA Accuracy: 100%

Warm Run:
Average TTFT: 0.290 sec
Average TPS: 21.25 tokens/sec

Cold Run:
Average TTFT: 2.287 sec
Average TPS: 6.80 tokens/sec

```
