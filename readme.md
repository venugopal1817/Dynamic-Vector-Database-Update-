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

