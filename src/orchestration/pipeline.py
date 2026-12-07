import time
from src.llm.demo_provider import DemoProvider
from src.llm.openai_provider import OpenAIProvider
from src.llm.gemini_provider import GeminiProvider
from src.policy.retriever import retrieve
from src.validation import validate_assessment
from src.config import settings


def _with_retry(fn, attempts=3, delay_seconds=15):
    """Retry a flaky provider call (transient 503/overload) before giving up. Used for both batch
    calls and their per-item fallback, so a single transient error doesn't crash an entire upload."""
    last_exc = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(delay_seconds)
    raise last_exc

class ReviewPipeline:
    def __init__(self, mode="demo", api_key=None, session_id="", model=None, embedding_model=None):
        if mode == "openai":
            self.provider = OpenAIProvider(api_key=api_key, model=model)
        elif mode == "gemini":
            self.provider = GeminiProvider(api_key=api_key, model=model)
        else:
            self.provider = DemoProvider()
        self.mode = mode
        self.session_id = session_id
        self.api_key = api_key
        self.embedding_model = embedding_model

    def run(self, review):
        # Surface similar past human-approved/corrected cases as reference examples for this
        # upload, so repeated reviewer corrections nudge future outputs on similar content.
        from src.database.repository import get_similar_feedback
        from src.policy.taxonomy import get_taxonomy
        few_shot_examples = get_similar_feedback(
            review.review_text, organization=review.source_organization, session_id=self.session_id
        )
        taxonomy_labels = get_taxonomy(session_id=self.session_id)

        classification = self.provider.classify(review.review_text, few_shot_examples=few_shot_examples, taxonomy_labels=taxonomy_labels)
        # Retrieval uses both original text and topics, so missed labels don't block retrieval.
        query = review.review_text + "\nTopics: " + ", ".join(classification.get("topics", []))
        # Retrieval is source-agnostic. Marketplace is review context, not a hard-coded KB filter.
        policies = retrieve(query, scope=review.jurisdiction, organization=review.source_organization, top_k=5,
                            session_id=self.session_id, api_key=self.api_key, provider=self.mode, embedding_model=self.embedding_model)
        context = [{
            "chunk_id": p["chunk_id"], "policy_id": p["chunk_id"],
            "title": p.get("metadata", {}).get("section", "Source document section"),
            "text": p["text"], **p.get("metadata", {}),
            "retrieval_score": p.get("retrieval_score"),
        } for p in policies]
        assessment = self.provider.assess(review.review_text, context, few_shot_examples=few_shot_examples)
        validation = validate_assessment(review.review_text, assessment, context)

        # Self-consistency check: LLMs can give an internally-consistent but different answer on
        # a repeat call even at temperature 0. A single call can't detect that; a second call can.
        # Only worth the extra cost/latency for real LLM providers, and only when the first call
        # already passed deterministic validation (no point re-checking an already-flagged result).
        if self.mode in ("openai", "gemini") and validation["status"] == "PASS":
            second_assessment = self.provider.assess(review.review_text, context, few_shot_examples=few_shot_examples)
            first_overall = assessment.get("overall_assessment")
            second_overall = second_assessment.get("overall_assessment")
            validation["self_consistency_checked"] = True
            validation["self_consistency_second_overall_assessment"] = second_overall
            if second_overall != first_overall:
                validation["status"] = "NEEDS_HUMAN_REVIEW"
                validation["errors"] = validation["errors"] + [
                    f"Self-consistency check disagreed: repeat call returned '{second_overall}' instead of '{first_overall}'."
                ]
        else:
            validation["self_consistency_checked"] = False

        return {"mode": self.mode, "classification": classification, "retrieved_policies": context,
                "assessment": assessment, "validation": validation}

    def run_batch(self, reviews, classify_batch_size=None, assess_batch_size=None):
        """Batched version of run() for large uploads: groups many reviews into a few classify
        calls and a few assess calls instead of one call per review per step, cutting LLM call
        count roughly in proportion to batch size. Retrieval stays per-review (local vector/lexical
        search, not an LLM call, so batching it buys nothing and each review needs its own context
        anyway). Classification is safe to batch (no shared context between reviews). Assessment is
        batched in smaller groups by default because each review's policy_chunks differ, and an
        isolation failure there (the model mixing evidence between two reviews) is a real risk the
        single-item path doesn't have - validate_assessment still catches a wrong policy_id/evidence
        per review, but cannot tell WHICH other review's content leaked in.
        Self-consistency re-checking is skipped in batch mode by default - it's the call-reduction
        path, re-doubling the assess calls here would defeat the point. Few-shot feedback examples
        are also skipped in batch mode to keep the batched prompt simpler; use run() per-review if
        that matters for a given upload.
        If a batch call fails (API error, malformed/mismatched response), that batch falls back to
        one run() call per review in it, so one bad batch never silently drops results."""
        from src.database.repository import get_similar_feedback
        from src.policy.taxonomy import get_taxonomy
        classify_batch_size = classify_batch_size or settings.classify_batch_size
        assess_batch_size = assess_batch_size or settings.assess_batch_size
        taxonomy_labels = get_taxonomy(session_id=self.session_id)
        results = {}

        if self.mode not in ("openai", "gemini"):
            for review in reviews:
                results[review.review_id] = self.run(review)
            return results

        classifications = {}
        for chunk in _chunked(reviews, classify_batch_size):
            try:
                batch_items = [{"review_id": r.review_id, "review_text": r.review_text} for r in chunk]
                classifications.update(_with_retry(lambda: self.provider.classify_batch(batch_items, taxonomy_labels=taxonomy_labels), attempts=2, delay_seconds=5))
            except Exception:
                for review in chunk:
                    classifications[review.review_id] = _with_retry(lambda r=review: self.provider.classify(r.review_text, taxonomy_labels=taxonomy_labels))

        contexts = {}
        for review in reviews:
            classification = classifications[review.review_id]
            query = review.review_text + "\nTopics: " + ", ".join(classification.get("topics", []))
            policies = retrieve(query, scope=review.jurisdiction, organization=review.source_organization, top_k=5,
                                session_id=self.session_id, api_key=self.api_key, provider=self.mode, embedding_model=self.embedding_model)
            contexts[review.review_id] = [{
                "chunk_id": p["chunk_id"], "policy_id": p["chunk_id"],
                "title": p.get("metadata", {}).get("section", "Source document section"),
                "text": p["text"], **p.get("metadata", {}),
                "retrieval_score": p.get("retrieval_score"),
            } for p in policies]

        assessments = {}
        for chunk in _chunked(reviews, assess_batch_size):
            try:
                batch_items = [{"review_id": r.review_id, "review_text": r.review_text,
                                 "policy_chunks": contexts[r.review_id]} for r in chunk]
                assessments.update(_with_retry(lambda: self.provider.assess_batch(batch_items), attempts=2, delay_seconds=5))
            except Exception:
                for review in chunk:
                    assessments[review.review_id] = _with_retry(
                        lambda r=review: self.provider.assess(r.review_text, contexts[r.review_id])
                    )

        for review in reviews:
            assessment = assessments[review.review_id]
            context = contexts[review.review_id]
            validation = validate_assessment(review.review_text, assessment, context)
            validation["self_consistency_checked"] = False
            results[review.review_id] = {
                "mode": self.mode, "classification": classifications[review.review_id],
                "retrieved_policies": context, "assessment": assessment, "validation": validation,
            }
        return results


def _chunked(items, size):
    items = list(items)
    for i in range(0, len(items), max(size, 1)):
        yield items[i:i + size]
