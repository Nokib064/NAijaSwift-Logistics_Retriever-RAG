# NaijaSwift Logistics — Custom RAG Retriever

A lightweight, framework-free semantic retriever built from scratch in Python to help NaijaSwift Logistics' support team quickly query the company's Customer Delivery Policy.

## Overview

This project implements a dense vector retrieval pipeline without using high-level orchestration frameworks (such as LangChain) or external vector databases. It splits the policy text into sentence-aware chunks, generates vector embeddings via an OpenAI-compatible API, and ranks chunks using NumPy cosine similarity.

## Features

- **Sentence-Aware Chunking:** Splits raw policy text cleanly at sentence boundaries and groups sentences into coherent 1–2 sentence chunks.
- **Batch Embedding Generation:** Embeds all knowledge base chunks in a single API request and stores `(chunk_text, embedding_vector)` pairs in memory.
- **Custom Cosine Similarity:** Computes exact cosine similarity from scratch using `numpy`.
- **Top-K Retrieval & Threshold Filtering:** Returns the top `k` most relevant policy chunks ranked by descending similarity score, with an optional `min_score` cutoff parameter.

## Project Structure

```text
.
├── retriever.py      # Chunking, embedding, cosine similarity, and retrieval logic + test queries
├── .env              # API configuration (not tracked in version control)
└── README.md         # Project documentation
```

## Setup & Installation

### 1. Prerequisites
- Python 3.9+
- An OpenAI-compatible embedding API endpoint and key

### 2. Install Dependencies
```bash
pip install openai numpy python-dotenv
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory:
```env
EMBEDDING_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://openai.com
MODEL_NAME=text-embedding-3-small
```

## Usage

Run the script to build the in-memory knowledge base and execute the evaluation test suite:

```bash
python retriever.py
```

### Core Functions

- `split_into_sentences(text)`: Uses regex lookbehinds to split text on punctuation (`.`, `!`, `?`).
- `sentence_aware_chunks(text, target_size=140)`: Groups sentences up to a character threshold so chunks remain 1–2 full sentences long.
- `cosine_similarity(vec_a, vec_b)`: Calculates $\frac{A \cdot B}{\|A\| \|B\|}$ using NumPy.
- `retrieve(query, knowledge_base, k=3, min_score=0.0)`: Embeds the user query, filters results meeting `min_score`, and returns the top `k` `(chunk, score)` pairs.

## Evaluation & Findings

The retriever was tested against five customer support queries:

| # | Test Query | Expected Policy Section | Retrieved in Top 3? | Top Score |
|---|---|---|---|---|
| 1 | *"How long will my package take to get to Kano?"* | Delivery timelines (3–5 working days outside Lagos) | Yes (Rank 1) | `0.5790` |
| 2 | *"My phone arrived with a broken screen. What should I do?"* | Damaged/missing items (report within 48 hours with photos) | Yes (Rank 1) | `0.5409` |
| 3 | *"Can I send my gold necklace through you?"* | Prohibited items (*"Cash, jewellery, live animals..."*) | No (`< 0.4028`) | `0.4608` |
| 4 | *"I changed my mind about sending the parcel. Will I be charged?"* | Cancellation policy (free before pickup; NGN 1,000 after) | Yes (Rank 2) | `0.5326` |
| 5 | *"Do you deliver to Ghana?"* | *Out of scope* (Policy only covers Nigeria's 36 states & FCT) | N/A (False positive) | `0.5877` |
