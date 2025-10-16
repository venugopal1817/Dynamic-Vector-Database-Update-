# Dynamic Vector Database Update Pipeline

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![Chroma DB](https://img.shields.io/badge/VectorDB-Chroma-green)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Overview

This project demonstrates a **dynamic, real-world workflow for maintaining a vector database (VectorDB) for documents**. It is designed to handle:

- PDFs, TXT, DOCX, and DOC files.
- Incremental updates to the vector database without redundant embeddings.
- File hashing to detect changes efficiently.
- Chunking documents for better embedding and retrieval.

This setup simulates **real-time document ingestion**, ideal for enterprise search, knowledge bases, or retrieval-augmented generation (RAG) workflows.

---

## Project Structure
project/
│
├── 2024-congress/          # Baseline documents (PDFs, TXT, DOCX)
├── 2025-congress/          # New / updated documents
├── vector_db/              # Chroma VectorDB storage folder
├── hash_registry.json      # JSON registry storing file hashes & chunk info
├── step1_baseline.py       # Script to embed 2024 documents
├── step2_update.py         # Script to update VectorDB with 2025 documents
├── README.md               # This document
└── requirements.txt        # Python dependencies

Step 1: Baseline Embedding (2024 Folder)

Read all files from the 2024-congress folder.

Compute file hash (SHA256) to uniquely identify the file content.

Chunk the text using RecursiveCharacterTextSplitter:

chunk_size=1000, chunk_overlap=100.

Embed chunks using an OpenAI embedding model (or any other free embedding model for demo).

Upsert vectors into a Chroma VectorDB.

Store metadata in a JSON registry (hash_registry.json) for each file:

{
    "CDOC-common.pdf": {
        "file_hash": "abc123...",
        "chunks": ["CDOC-common.pdf_chunk_0", "CDOC-common.pdf_chunk_1", ...]
    }
}


Verification

Check total vectors and unique files embedded:

docs = vectordb.get()
all_sources = [meta['source'] for meta in docs['metadatas']]
print(f"Total vectors: {len(all_sources)}")
print(f"Unique source files embedded: {len(set(all_sources))}")



Step 2: Incremental Update (2025 Folder)
Goal

Dynamically update the VectorDB with new or modified documents.

Avoid re-embedding unchanged files.

Workflow

List all files in 2025-congress.

Compute SHA256 hash of each file.

Compare hash with baseline registry (hash_registry.json):

NEW files → embed and add.

CHANGED files → re-embed and upsert (overwrite old chunks).

UNCHANGED files → skip.

Read file content and chunk it.

Upsert chunks into VectorDB with unique IDs.

Update registry with new hash & chunk IDs.

Persist VectorDB and save updated hash_registry.json.

Debug-Friendly Outputs

Files detected: NEW / CHANGED / Unchanged.

Extracted text length.

Number of chunks created.

Confirmation after embedding/upserting each file.

Sample Output:

🔄 NEW file: CDOC-119hdoc1.pdf, hash: abc123...
Extracted text length: 10234
Chunks created: 12
✅ Upserted 12 chunks for CDOC-119hdoc1.pdf

🔄 CHANGED file: sample_1.txt, hash: def456...
Extracted text length: 512
Chunks created: 1
✅ Upserted 1 chunk for sample_1.txt

✅ VectorDB and registry updated for 2025 folder.

Technical Notes

File Hashing

Uses SHA256 to detect content changes.

Lightweight and fast for incremental comparison.

Chunking

Uses RecursiveCharacterTextSplitter from LangChain.

Ensures large documents are split for efficient embedding and retrieval.

VectorDB

Chroma DB stores vectors with metadata: source and chunk.

Supports upserts: updating existing vectors for changed files.

Versioning

Current design overwrites changed file vectors.

Old versions are not kept.

Optional: use versioned chunk IDs or timestamps to maintain history.


