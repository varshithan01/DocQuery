![DocQuery features](docs/01-features.png)

# DocQuery

Ask questions about your PDF, TXT and Markdown files and get answers with citations.
AI answers come from my [LLM Gateway](https://github.com/varshithan01/LLM-Gateway).

![Contents](docs/05-contents.png)

## Features
- Hybrid search: vector and BM25 results combined with reciprocal rank fusion
- Cross-encoder reranking of the top 20 passages down to 5
- Citations with file name and page, with invalid citation numbers rejected
- Refusal when the documents do not contain the answer
- Duplicate detection, upload size limit and a simple web page

## How it works
![Retrieval journey](docs/02-pipeline.png)

```mermaid
flowchart LR
  A[Upload] --> B[Chunk] --> C[(ChromaDB + BM25)]
  Q[Question] --> C --> R[Rerank] --> G[LLM Gateway] --> V[Check citations] --> Z[Answer]
```

![Workspace concept](docs/03-workspace.png)

## Tech stack
![Tech stack](docs/04-stack.png)

## Quick start
1. Start the [LLM Gateway](https://github.com/varshithan01/LLM-Gateway) on port 8000.
2. Copy `.env.example` to `.env` and set:

        GATEWAY_URL=http://host.docker.internal:8000
        GATEWAY_KEY=demo-key

3. Run `docker compose up -d --build`
4. Open http://localhost:8001

`demo-key` is for local use only.

## Evaluation
Retrieval only, on 24 answerable questions from the 30-case set:

| Strategy | Hit rate@5 | MRR | Mean search |
|---|---|---|---|
| Vector only | 0.958 | 0.826 | 63.0 ms |
| Hybrid | 0.958 | 0.851 | 65.1 ms |
| Hybrid + reranker | 0.958 | 0.847 | 2085.9 ms |

Reranking did not improve retrieval in this run and was much slower.
Citation accuracy, correct refusals and answer time are not measured yet.

## Limitations
- Citation support is checked by word overlap, not by meaning.
- Text is sent to a cloud provider if the gateway has a cloud API key.
- Small local models can be too slow and time out.
