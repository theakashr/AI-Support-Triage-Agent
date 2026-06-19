# AI Support Triage Agent

## Problem Statement

The goal of this project is to build a terminal-based support triage agent capable of handling support tickets across three ecosystems: HackerRank, Claude, and Visa. The agent leverages a multi-agent architecture to classify requests, assess risk, retrieve relevant context using RAG, and generate accurate responses strictly based on the provided corpus. It intelligently escalates issues that are high-risk or unsupported.

## Architecture & Multi-Agent Design

The solution implements a robust multi-agent pipeline:

1. **Agent 1: Ticket Understanding Agent** (`classifier.py`) - Extracts intent and categorizes `request_type`.
2. **Agent 2: Domain Agent** (`classifier.py`) - Identifies the correct company/domain.
3. **Agent 3: Product Area Agent** (`classifier.py`) - Classifies the issue into one of 10 specific product areas.
4. **Agent 4: Risk Detection Agent** (`risk_engine.py`) - Analyzes the ticket for potential threats and assigns a risk level (LOW to CRITICAL).
5. **Agent 5: Retrieval Agent** (`retrieval.py`) - Performs RAG chunking and FAISS vector search to find relevant context.
6. **Agent 6: Response Agent** (`response_generator.py`) - Generates a safe response using only the retrieved corpus.
7. **Agent 7: Confidence Agent** (`confidence.py`) - Calculates an aggregated confidence score based on classification, retrieval, and response metrics.
8. **Agent 8: Escalation Agent** (`explainability.py`) - Evaluates all gathered signals to decide whether to `reply` or `escalate`.

## RAG Retrieval & Semantic Search

- **Chunking**: The corpus text is divided into chunks of 500 words with an overlap of 50 words to maintain context.
- **Embeddings**: We use `all-MiniLM-L6-v2` via `sentence-transformers` to generate dense vector embeddings.
- **FAISS Search**: The embeddings are stored in a local FAISS index (L2 distance), allowing for rapid semantic search to fetch the top 5 most relevant documents for each incoming query.

## Explainable AI & Confidence Scoring

- **Justifications**: The agent provides clear justifications for its routing decisions (e.g., "High-risk payment issue", "Low confidence score").
- **Confidence Scoring**: Confidence is a weighted sum: `0.3 * Classification + 0.4 * Retrieval + 0.3 * Response`. Distance metrics from FAISS are mapped heuristics to derive retrieval confidence.

## Safety Guardrails & Automatic Escalation

The agent adheres strictly to the corpus. It:
- Does not use the internet or external knowledge bases.
- Avoids hallucinations by explicit LLM prompting rules.
- Escalates tickets if Risk is HIGH or CRITICAL, Confidence < 70%, no documents are retrieved, or the request is out of scope.

## Audit Logging & Analytics

- **Logging**: All steps, intermediate outputs, and scores are logged locally to `log.txt`.
- **Analytics**: Upon completion, the system generates a Rich terminal UI report detailing processing time, total replied vs escalated, average confidence, risk distribution, and top product areas.

## Installation

1. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Or `venv\Scripts\activate` on Windows
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your Gemini API key:
   ```bash
   export GEMINI_API_KEY="your_api_key_here" # Or set in Windows environment
   ```

## Usage

Ensure that the required corpus files are present in `data/hackerrank`, `data/claude`, and `data/visa`. Also, ensure that `support_tickets/support_tickets.csv` is present.

Run the application:
```bash
python code/main.py
```

## Output Format

The output is generated at `support_tickets/output.csv` with exactly the following columns:
`status`, `product_area`, `response`, `justification`, `request_type`.

## Assumptions
- Python 3.9+ is used.
- The user has sufficient quota on their Gemini API Key.
- `support_tickets.csv` contains columns `issue`, `subject`, and `company`.

## Future Improvements
- Implement a persistent Vector Database (like Pinecone or Chroma) for scalable and persistent index storage rather than building FAISS dynamically on each run.
- Add advanced NLP preprocessing for multilingual support tickets.
- Integrate an async pipeline for concurrent ticket processing.
