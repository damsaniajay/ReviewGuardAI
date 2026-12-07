# Reference inputs (read-only examples)

This directory contains **illustrative input documents** for exercising ReviewGuard AI's source-agnostic ingestion and RAG pipeline.

- These files are examples to upload through the Knowledge Base UI or ingest through the ingestion API/code.
- They are not automatically loaded, indexed, or treated as active policy sources at application startup.
- All organizations, policies, clauses, examples, and expected retrieval labels in this directory are synthetic. They are not legal advice and must not be represented as real company policies or regulatory requirements.
- Do not use the synthetic documents to make real-world compliance decisions.
- Replace them with authorized, current source documents and verify source, jurisdiction, version, and effective dates before operational use.

Suggested metadata when manually ingesting:

| File | organization | jurisdiction | version | is_authoritative |
|---|---|---|---|---|
| `policies/northstar_marketplace_community_policy.md` | Northstar Demo | Global-demo | 1.0 | false |
| `policies/orbit_social_content_policy.md` | Orbit Demo | Global-demo | 1.0 | false |
| `terms_and_conditions/cloudcart_service_terms.md` | CloudCart Demo | Global-demo | 1.0 | false |
| `procedures/returns_and_complaints_procedure.md` | CloudCart Demo | Global-demo | 1.0 | false |

The taxonomy and evaluation files are reference inputs for the classification/assessment and retrieval-evaluation layers. They are not policy sources and should not be indexed as if they were enforceable policy text.
