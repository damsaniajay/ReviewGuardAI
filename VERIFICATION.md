# Verification report — source-agnostic RAG update

## Implemented in this build
- Removed bundled provider-specific policy snapshots and fixed policy IDs.
- Added upload-based ingestion for PDF, DOCX, TXT, Markdown, HTML, JSON and CSV reference documents.
- Added extraction, heading/paragraph-aware chunking, configurable chunk size/overlap and source metadata.
- Added persistent Chroma indexing with configurable OpenAI embeddings; without an API key, Chroma's default embedding function is used.
- Added hybrid retrieval using vector similarity and BM25-style lexical ranking, combined with Reciprocal Rank Fusion.
- Added optional cross-encoder reranking when `sentence-transformers` is installed and `RERANKER_MODEL` is configured.
- Added source-version activation: newer uploads for the same source name, organization and jurisdiction become active; older versions are retained but excluded from retrieval.
- Added generic jurisdiction and source-organization filters, source listing/deletion, source provenance in retrieved context, and a weak-match abstention check.
- Removed the fixed topic taxonomy from the OpenAI classification prompt. Topics are generated from the review content.
- Made review CSV ingestion accept only `review_id`, `review_text` and `rating` as required columns; source platform, jurisdiction, organization and product fields are optional.
- Generalized external case tracking labels and report language.

## Automated checks
- Python compilation: passed.
- Unit tests: 9 passed.
- Tests cover generic CSV ingestion and heading/paragraph-aware chunking.

## Not verified in this environment
- ChromaDB is not installed in the current execution environment, so a live vector-index ingestion/retrieval integration test was not run.
- No live OpenAI embedding or chat completion was run.
- Cross-encoder reranking was not run.
- OCR for scanned PDFs, live URL crawling, independent source authenticity verification, authentication, multi-tenancy and production deployment controls are not included.

## Important implementation boundaries
- The `is_authoritative` flag is supplied by the uploader; the system does not independently verify a source's authenticity.
- HTML ingestion parses uploaded HTML files; it does not crawl URLs.
- The no-key demo provider remains heuristic and does not interpret source documents.
- Retrieval quality must be evaluated with a human-labelled query-to-relevant-chunk dataset before relying on it for consequential decisions.
- This is a local POC, not a production-ready compliance decision system.

Run locally:
```bash
pip install -r requirements.txt
cp .env.example .env
# Add OPENAI_API_KEY for OpenAI chat and embeddings
streamlit run app.py
```
