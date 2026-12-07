# ReviewGuard AI — source-agnostic RAG POC

ReviewGuard AI is a local POC for reviewing user-supplied records against an ingested reference knowledge base. It is not tied to Amazon or any single policy provider. The source owner/authority remains responsible for final decisions.

## Generic RAG pipeline

1. **Document ingestion:** upload PDF, DOCX, TXT, Markdown, HTML, JSON or CSV reference documents.
2. **Extraction:** extract text from each supported file. HTML navigation/script/style elements are excluded.
3. **Metadata:** retain source name, organization, jurisdiction/scope, version, effective date, source URL and an explicit authoritative-source flag. These fields are user-supplied; the app does not independently verify source authenticity.
4. **Chunking:** split on headings and paragraph boundaries, with configurable chunk size and overlap. Section headings and full paragraph conditions are retained where possible.
5. **Embeddings and vector index:** persist chunks in Chroma. If `OPENAI_API_KEY` is configured, use the configured OpenAI embedding model; otherwise Chroma's default embedding function is used.
6. **Hybrid retrieval:** vector search and BM25-style lexical scoring run over the indexed chunks; Reciprocal Rank Fusion combines rankings and returns top-k chunks.
7. **Grounded assessment:** the LLM receives the original record and retrieved source chunks, including provenance metadata. It must not invent source identifiers.
8. **Validation and human review:** validate cited chunk IDs and exact evidence excerpts; human review remains required for consequential decisions.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env
# Add OPENAI_API_KEY for OpenAI chat + embedding mode
streamlit run app.py
```

Use the **Knowledge base** panel to upload reference documents before processing review CSVs. Review CSVs require only `review_id`, `review_text` and `rating`; `source_platform` (or legacy `marketplace`), `jurisdiction`, `source_organization` and product fields are optional. When jurisdiction or source organization is provided, retrieval filters the knowledge base to that scope. You can upload multiple documents; optional metadata applies to the selected batch. No source-specific policy IDs, topic taxonomy, marketplace, or provider rules are required by the ingestion/retrieval layer.

## Configuration

- `OPENAI_MODEL`: assessment/classification model.
- `EMBEDDING_MODEL`: OpenAI embedding model (default `text-embedding-3-small`).
- `CHUNK_SIZE`, `CHUNK_OVERLAP`: chunking controls in characters.
- `RETRIEVAL_TOP_K`: final number of retrieved chunks.
- `SOURCE_DIR`, `CHROMA_DIR`: local persistence paths.

Without an OpenAI key, demo mode remains heuristic and is not a meaningful policy interpreter. The Chroma default embedding function may need an initial model download. The POC currently does not implement OCR for scanned PDFs, automatic crawling, independent source authenticity verification, default cross-encoder reranking (optional via `RERANKER_MODEL` when `sentence-transformers` is installed), multi-tenant access controls, or production-grade authorization. HTML ingestion is for user-provided files, not live URL crawling.

## Evaluation

Evaluate retrieval independently from assessment using a human-labelled query-to-relevant-chunk dataset. Track Recall@K, Precision@K, MRR and no-result/abstention rates. Keep evaluation queries out of prompt examples. Test contradictory versions, scope/jurisdiction filters, and policy exceptions explicitly.

## Reference input documents (read-only examples)

The folder `data/reference_inputs/` contains synthetic, source-agnostic example inputs for learning and testing:

- `policies/` — two fictional platform/community policy documents.
- `terms_and_conditions/` — fictional service terms.
- `procedures/` — a fictional operational procedure.
- `taxonomy/` — configurable example topic and assessment labels.
- `samples/` — synthetic content cases with expected topics/outcomes.
- `evaluation/` — small retrieval and assessment smoke-test datasets.

These are **not automatically ingested or indexed**. Upload selected policy/terms/procedure documents through the Knowledge Base UI when you want to test ingestion. Taxonomy and evaluation files are reference inputs for the classification/evaluation layers, not policy documents. All content is synthetic and must not be used for real compliance decisions.
