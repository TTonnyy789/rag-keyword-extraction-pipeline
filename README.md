# RAG Keyword Extraction Pipeline

A background pipeline that generates searchable **keywords** for every document in a RAG knowledge base — so retrieval doesn't rely on embeddings alone. It turns unstructured support documents (manuals, Q&A pairs, product guides) into a keyword-tagged dataset that a hybrid (BM25 + dense) retriever can use.

Given a folder of documents with no metadata, this pipeline answers: *"What is this document actually about, in the vocabulary a customer would search with?"*

---

## Why keywords, if we already have embeddings?

Dense retrieval (embeddings) is good at *semantic* similarity but weak at exact terms — model numbers, certifications, feature names. A hybrid retriever (BM25 + dense) needs each document tagged with the specific terms customers actually search for, not just a vector. Writing those tags by hand for tens of thousands of documents isn't feasible, so this pipeline generates and maintains them automatically, incrementally, as new documents arrive.

---

## How it works

The pipeline runs in four sequential stages. Each stage is independently re-runnable (useful for iterating or backfilling).

```mermaid
flowchart LR
    A["1. Key Sentence\nExtraction"] --> B["2. Clustering"]
    B --> C["3. Keyword\nExtraction"]
    C --> D["4. Synonym Expansion\n+ Write-back"]

    A -.->|LLM picks the\nmost distinctive\nsentences per doc| A
    B -.->|UMAP + HDBSCAN\ngroup similar\nsentences| B
    C -.->|LLM extracts keywords\nper cluster| C
    D -.->|LLM adds user-facing\nsynonyms, dedupes| D
```

| Stage | What happens | Why |
|---|---|---|
| **1. Key sentence extraction** | An LLM reads each document and pulls out the 1–3 sentences that carry the most distinctive, searchable information (skips generic spec lists). | Feeding entire documents into every downstream step is slow and noisy — a handful of representative sentences carry most of the signal. |
| **2. Clustering** | Sentences are embedded, then grouped with **UMAP** (dimensionality reduction) + **HDBSCAN** (density clustering). Hyperparameters (neighbors, components, min cluster size) are grid-searched and **auto-selected** by a composite score (cluster validity, noise ratio, cluster count vs. corpus size) — no manual tuning per batch. | Extracting keywords sentence-by-sentence is redundant across near-duplicate content; clustering lets the LLM extract keywords once per *concept*, not once per *sentence*. |
| **3. Keyword extraction** | An LLM extracts representative keywords from each cluster, explicitly excluding generic terms (USB, HDMI, Bluetooth) and brand/model names (kept as a separate, structured field). | Produces a clean, deduplicated keyword vocabulary per topic cluster instead of per document. |
| **4. Synonym expansion + write-back** | Keywords are expanded with up to 2 user-facing synonyms each (cached to avoid repeat LLM calls), then mapped back onto their source documents and written to the knowledge base table. | Customers rarely use the exact term in the source document — synonym expansion closes that gap for BM25-style matching. |

Each stage emits progress events (stage started/completed, per-item progress) so a caller can poll for live status — see [API](#api) below.

---

## Architecture

```mermaid
graph TB
    subgraph Source["Knowledge Base"]
        DOCS[(Document table)]
    end

    subgraph Pipeline["Keyword Extraction Pipeline"]
        S1[Key Sentence Extraction]
        S2[Clustering<br/>UMAP + HDBSCAN]
        S3[Keyword Extraction]
        S4[Synonym Expansion]
    end

    subgraph Models["Models"]
        EMB[Sentence Embedding Model]
        LLM[Local LLM<br/>vLLM-served]
    end

    subgraph Storage["Artifact Storage"]
        VOL[(Volume: interim data,<br/>cached cluster models)]
    end

    DOCS --> S1 --> S2 --> S3 --> S4 --> DOCS
    S2 <--> EMB
    S1 <--> LLM
    S3 <--> LLM
    S4 <--> LLM
    S2 <--> VOL
```

The pipeline is exposed as a small **FastAPI** service so it can be triggered as an async background job and polled for progress — useful when a batch run takes longer than an HTTP request timeout.

---

## Tech stack

| Component | Choice | Purpose |
|---|---|---|
| API layer | FastAPI + Uvicorn | Trigger/poll the pipeline as background jobs |
| Embeddings | Sentence-Transformers (Qwen3-Embedding) | Encode key sentences before clustering |
| Clustering | UMAP + HDBSCAN | Group semantically similar sentences without a fixed cluster count |
| LLM tasks | OpenAI-compatible client → self-hosted vLLM | Key sentence extraction, keyword extraction, synonym expansion |
| Storage | Databricks table + volume | Source documents, interim artifacts, cached cluster models |
| Packaging | Docker + docker-compose (GPU) | Reproducible deployment |

---

## API

```
POST /pipeline/run          # trigger a run, returns a job_id
GET  /pipeline/status/{id}  # poll progress (stage, percent-through, ETA-ish)
GET  /pipeline/jobs         # list all jobs in the current process
```

**Trigger a full run:**
```json
POST /pipeline/run
{ "task": "single_batch" }
```

**Run specific stages only** (e.g. re-cluster without re-extracting sentences):
```json
POST /pipeline/run
{ "task": "series", "stages": ["clustering", "key_word_extraction"] }
```

**Poll status:**
```json
GET /pipeline/status/f47ac10b-58cc-4372-a567-0e02b2c3d479

{
  "status": "running",
  "current_stage": "clustering",
  "progress": {
    "file_type": "manuals",
    "file_type_index": 3,
    "file_type_total": 6,
    "message": "Running UMAP + HDBSCAN..."
  }
}
```

---

## Project structure

```
.
├── api.py                    # FastAPI app: trigger/poll pipeline as background jobs
├── main.py                   # CLI entry point for a single run
├── config.py                 # Env-driven config (Databricks, embedding model, proxy)
├── pipeline/
│   ├── keyword_extraction.py # KeywordExtractor: the 4-stage orchestration + Databricks I/O
│   ├── gpt_operator.py       # LLM client wrapper + task-specific request formatting
│   └── prompt.py             # Prompt templates for every LLM task
├── product_overview_key.md   # Sample product catalog used to filter brand/model names
├── Dockerfile / docker-compose.yml
└── requirements.txt
```

---

## Setup

```bash
cp .env.example .env      # fill in your Databricks + AWS + local-LLM values
pip install -r requirements.txt
```

Run locally:
```bash
python main.py
```

Run as an API (Docker, GPU required for the embedding model):
```bash
docker compose up --build
# POST http://localhost:8888/pipeline/run
```

### What you'll need

- A document table (this repo assumes Databricks SQL, but the connector is a thin, swappable layer)
- A local or hosted OpenAI-compatible LLM endpoint (developed against a self-hosted `gpt-oss` model via vLLM)
- A sentence-embedding model for the clustering step (defaults to Qwen3-Embedding)

---

## Notes

This is a portfolio version of an internal pipeline: proprietary catalog-sync tooling and internal infrastructure endpoints have been removed/genericized. The core algorithm — auto-parameter-selected UMAP+HDBSCAN clustering feeding staged LLM keyword extraction — is unchanged.
