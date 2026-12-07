"""Reuses the existing hybrid retriever + active LLM provider so reviewers can ask
free-form questions about ingested policy documents, grounded the same way assessments are."""
from src.llm.demo_provider import DemoProvider
from src.llm.openai_provider import OpenAIProvider
from src.llm.gemini_provider import GeminiProvider
from src.policy.retriever import retrieve

_PROVIDERS = {"openai": OpenAIProvider, "gemini": GeminiProvider, "demo": DemoProvider}


def answer_policy_question(question, mode="demo", organization=None, jurisdiction=None, history=None,
                            api_key=None, session_id="", model=None, embedding_model=None):
    provider_cls = _PROVIDERS.get(mode, DemoProvider)
    provider = provider_cls(api_key=api_key, model=model) if mode in ("openai", "gemini") else provider_cls()
    chunks = retrieve(question, scope=jurisdiction, organization=organization, top_k=5,
                       session_id=session_id, api_key=api_key, provider=mode if mode in ("openai", "gemini") else None,
                       embedding_model=embedding_model)
    context = [{
        "chunk_id": c["chunk_id"], "source_name": c.get("metadata", {}).get("source_name", ""),
        "section": c.get("metadata", {}).get("section", ""), "text": c["text"],
    } for c in chunks]
    answer = provider.chat(question, context, history=history)
    return {"answer": answer, "cited_chunks": context}
