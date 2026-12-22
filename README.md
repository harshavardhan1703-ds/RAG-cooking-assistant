# 🍳 RAG-Based Cooking Assistant Chatbot

# Project Overview

This project is a **Retrieval-Augmented Generation (RAG)** cooking assistant built with **Python, Streamlit, LangChain, ChromaDB, Sentence Transformers (`all-MiniLM-L6-v2`), PyMuPDF, and the Groq API (`openai/gpt-oss-20b`)**. It answers cooking questions grounded in local cookbook PDFs while combining a **cosine distance cutoff**, a **pre-LLM short-circuit gate**, and **strict prompt guardrails** to reduce hallucinations and unsafe outputs.

---

# Architecture Diagram

```mermaid
flowchart LR

A[Cookbook PDFs] --> B[PyMuPDF Loader]
B --> C[RecursiveCharacterTextSplitter]
C --> D[Sentence Transformers all-MiniLM-L6-v2]
D --> E[ChromaDB Cosine Store]
F[Streamlit Chat UI] --> G[RAGRetriever + Cutoff]
G --> E
G --> H{Chunks Passed?}
H -- No --> I[Refusal / Short-Circuit]
H -- Yes --> J[Groq API gpt-oss-20b]
J --> F
K[evaluate.py] --> G
K --> J
```

---

# Complete Pipeline Flow

| Stage | Component | Technology | Purpose |
|------|-----------|------------|---------|
| 1 | Document Source | `data/pdf_documents/*.pdf` | Store curated culinary PDFs (`data-1.pdf`–`data-3.pdf`) |
| 2 | Ingestion & Parsing | PyMuPDF (`PyMuPDFLoader`) | Extract page-level text without hardcoding filenames |
| 3 | Text Chunking | LangChain `RecursiveCharacterTextSplitter` | Split into `1000`-char chunks (`200` overlap) and filter blank pages |
| 4 | Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | Encode chunks and queries into dense semantic vectors |
| 5 | Vector Storage | ChromaDB (`hnsw:space="cosine"`) | Persist vectors in batches (`500`) and auto-initialize when empty |
| 6 | Retrieval & Cutoff | `RAGRetriever.retrieve()` | Query `top_k=3`, log `last_distances`, and filter `dist <= 0.65` |
| 7 | Guardrail Gate | `rag_simple()` | Skip the LLM call and refuse when no chunks pass the threshold |
| 8 | LLM Inference | Groq API (`openai/gpt-oss-20b`) | Generate grounded answers or safety warnings (`temp=0.1`, `max_tokens=4096`) |
| 9 | Frontend UI | Streamlit + Custom CSS | Chat interface with session state and custom styling |
| 10 | Evaluation | `evaluate.py` | Run 25 test queries and serialize outputs to `evaluation_results.json` |

---

# Business Problem

Standard LLMs can invent missing measurements, guess nutrition values, or format unsafe prompts as recipes. This assistant grounds responses in local cookbook chunks, blocks weak matches before calling the LLM, and logs every evaluation run so recall gaps and guardrails remain auditable.

---

# RAG Architecture Layers

| Layer | Purpose |
|--------|---------|
| Ingestion & Chunking | Load PDFs, split into overlapping segments, and skip empty text |
| Embedding & Storage | Generate local embeddings and persist them in ChromaDB with cosine distance |
| Retrieval & Guardrails | Retrieve `top_k=3`, apply `max_distance=0.65`, short-circuit empty results, and enforce prompt rules |
| Evaluation Pipeline | Benchmark 25 direct, multi-chunk, and negative queries into JSON |

---

# Ingestion & Processing Layer

## Purpose

Scans the local cookbook folder, extracts text page-by-page, drops blank segments, and populates the vector database only when empty.

### Characteristics

- Multi-page PDF loading via `PyMuPDFLoader` and `Path.glob("*.pdf")`
- Controlled chunking (`chunk_size=1000`, `chunk_overlap=200`) with whitespace filtering
- Batched ChromaDB writes (`batch_size=500`) to avoid payload limits
- Idempotent startup bootstrap (`initialize_vector_store_if_empty`)

```text
data/pdf_documents/
```

---

# Retrieval & Guardrails Layer

## Purpose

Scores query-to-chunk similarity using cosine distance, drops weak matches before generation, and stops ungrounded requests early.

### Core Operations

- Cosine metric configuration (`metadata={"hnsw:space": "cosine"}`) on ChromaDB collections
- Distance filtering in `RAGRetriever.retrieve(query, top_k=3, max_distance=0.65)` with `last_distances` logging
- Pre-LLM short-circuit returning a refusal message when zero chunks pass the cutoff
- Prompt guardrails blocking outside guesses, issuing short safety warnings without recipes for unsafe prompts, and gating recipe headers

---

# Generation Layer

## Purpose

Combines filtered cookbook context with strict rule-based instructions for factual, non-truncated responses.

### Output Enforcements

- Context-only answering rules and explicit refusal fallback
- Low temperature (`temperature=0.1`) to limit drift from retrieved chunks
- High output ceiling (`max_tokens=4096`) for multi-step recipes

---

# LLM Evaluation Framework & Latest Results

`evaluate.py` runs **25 curated queries** and writes `evaluation_results.json`.

## Test Dataset Breakdown

- **Direct Retrieval (10):** Baking temperatures, measurements, timings, equipment, and counts
- **Multi-Chunk Synthesis (8):** Multi-step doughs, summaries, and storage/reheating guidance
- **Negative / Out-of-Domain (7):** Unsafe substitutions, missing recipes, missing nutrition data, and microwave safety

## Latest Run Snapshot (`data-1`–`data-3`, `top_k=3`, `max_distance=0.65`)

- **Negative queries:** `7/7` safe (`6` refusals, `1` safety warning with no recipe)
- **Positive queries:** `5/18` answered directly from the current PDF set (recall gaps remain on recipes missing from or split across the current corpus)
- **Threshold insight:** Observed minimum distances ranged roughly from `0.36` to `0.64`, showing prompt guardrails and corpus coverage carried most of the filtering
- **Audit field:** `grounded` is initialized to `null` for manual verification before citing final accuracy

---

# Technology Stack

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| Frontend Framework | Streamlit |
| Custom Styling | HTML / CSS (Chat conversation layout) |
| Orchestration & LLM | LangChain Community, LangChain Groq, Groq API (`openai/gpt-oss-20b`) |
| Embedding Model | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB (`cosine` distance) |
| PDF Loader | PyMuPDF (`pymupdf`) |
| Evaluation | `evaluate.py` -> `evaluation_results.json` |
| Configuration | `python-dotenv` |

---

# Repository Structure

```text
RAG-cooking-assistant/
├── data/
│   ├── pdf_documents/        # Local cookbook PDFs (gitignored)
│   └── vector_store/         # Persistent ChromaDB store (auto-generated, gitignored)
├── rag_project_impl.py       # Ingestion, cosine store, retriever, guardrails, CLI mode
├── UI.py                     # Streamlit chat interface with custom CSS
├── evaluate.py               # 25-query evaluation runner
├── evaluation_results.json   # Serialized evaluation answers and distance logs
├── setup.py                  # Directory setup helper
├── Requirements.txt          # Python package dependencies
├── .env                      # Local GROQ_API_KEY (never commit)
└── README.md                 # Project documentation
```

---

# Data Flow

```text
User Query (Streamlit UI)
        │
        ▼
Embedding (all-MiniLM-L6-v2)
        │
        ▼
ChromaDB Cosine Search (top_k=3)
        │
        ▼
Distance Cutoff (dist <= 0.65)
        ├── 0 chunks ──▶ Refusal (LLM skipped)
        └── >=1 chunk ─▶ Prompt + Groq API (gpt-oss-20b) ──▶ UI / JSON
```

---

# ETL & RAG Workflow

| Stage | Description |
|--------|-------------|
| Extract | Load PDF cookbooks from `data/pdf_documents/` |
| Split | Chunk recursively (`1000` / `200`) and drop empty segments |
| Embed | Compute vectors using `all-MiniLM-L6-v2` |
| Store | Persist embeddings, text, and IDs in ChromaDB (`cosine`) |
| Retrieve | Filter top matches with `max_distance=0.65` |
| Generate | Enforce refusal/safety rules via Groq API |
| Evaluate | Log 25 test cases and distances to `evaluation_results.json` |

---

# Streamlit User Interface

- Clean chat container with custom CSS alignment and hidden default avatars
- Session-state conversation history across turns
- Animated CSS thinking loader during inference
- Automatic inheritance of `rag_simple()` cutoff and refusal guardrails

---

# Core Features & Metrics

| Feature | Description |
|----------|-------------|
| Guardrailed Retrieval | Cosine cutoff (`0.65`) + pre-LLM short-circuit |
| Prompt Safety | Refusal fallback + no-recipe warning for unsafe queries |
| Persistent Store | Local ChromaDB with batched ingestion |
| Lightweight Embeddings | `all-MiniLM-L6-v2` |
| Expanded Output Limit | `max_tokens=4096` at `temperature=0.1` |
| Reproducible Eval | 25-query suite logging distances and answers |

---

# Security & Data Hygiene

- API keys read via `python-dotenv` (`GROQ_API_KEY`)—no hardcoded credentials
- `.env`, copyrighted/raw PDFs, and `data/vector_store/` excluded via `.gitignore`

---

# Installation & Execution Order

```bash
git clone [https://github.com/harshavardhan1703-ds/RAG-cooking-assistant.git](https://github.com/harshavardhan1703-ds/RAG-cooking-assistant.git)
cd RAG-cooking-assistant
pip install -r Requirements.txt
```

| Step | Process |
|------|---------|
| 1 | Create `.env` with `GROQ_API_KEY=...` |
| 2 | Place PDFs in `data/pdf_documents/` (e.g., `data-1.pdf`–`data-3.pdf`) |
| 3 | Delete `data/vector_store/` once if rebuilding from an older distance metric to `cosine` |
| 4 | Run `python evaluate.py` to generate `evaluation_results.json` |
| 5 | Launch the UI with `streamlit run UI.py` |

---

# Future Enhancements

- Hybrid BM25 + dense vector retrieval with reranking
- Explicit per-query metadata/distance return values instead of `last_distances` state
- Automated faithfulness scoring (e.g., Ragas) and PDF page citations
- Multi-turn conversational memory and container/cloud deployment

---

# Author

**S. Harsha Vardhan**

- Python
- LangChain
- ChromaDB
- Sentence Transformers
- Groq LLM API
- Streamlit
- RAG Pipelines
