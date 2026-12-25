# Retrieval-augmented generation
## How RAG works
Documents are cut into chunks and indexed. For each question the retriever finds the most relevant chunks, and a language model writes an answer using only that context, citing it. This reduces hallucination and allows updates without retraining.
## Retrieval methods
BM25 matches words and weighs rare terms higher. Embeddings compare meaning, so they handle synonyms. Hybrid search combines both rankings, for example with reciprocal rank fusion.
