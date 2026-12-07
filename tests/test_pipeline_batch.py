from unittest.mock import MagicMock
from src.orchestration.pipeline import ReviewPipeline
from src.schemas import Review


def _review(rid, text):
    return Review(review_id=rid, product_id="P1", product_title="Widget", review_text=text, rating=3, source_platform="Test")


def _make_pipeline(provider, mode="gemini"):
    pipeline = ReviewPipeline.__new__(ReviewPipeline)
    pipeline.provider = provider
    pipeline.mode = mode
    pipeline.session_id = ""
    pipeline.api_key = None
    pipeline.embedding_model = None
    return pipeline


def test_batch_classify_and_assess_map_correctly_by_id(monkeypatch):
    monkeypatch.setattr("src.orchestration.pipeline.retrieve", lambda *a, **k: [])
    provider = MagicMock()
    provider.classify_batch.return_value = {
        "R1": {"primary_topic": "A", "topics": ["A"], "rationale": "x"},
        "R2": {"primary_topic": "B", "topics": ["B"], "rationale": "y"},
    }
    provider.assess_batch.return_value = {
        "R1": {"overall_assessment": "LEGITIMATE_PRODUCT_FEEDBACK", "findings": [], "summary": "s1"},
        "R2": {"overall_assessment": "POTENTIAL_VIOLATION", "findings": [], "summary": "s2"},
    }
    pipeline = _make_pipeline(provider)
    results = pipeline.run_batch([_review("R1", "good product"), _review("R2", "never arrived")])

    assert results["R1"]["assessment"]["overall_assessment"] == "LEGITIMATE_PRODUCT_FEEDBACK"
    assert results["R2"]["assessment"]["overall_assessment"] == "POTENTIAL_VIOLATION"
    assert results["R1"]["classification"]["primary_topic"] == "A"
    assert results["R2"]["classification"]["primary_topic"] == "B"


def test_batch_falls_back_to_per_item_on_failure(monkeypatch):
    monkeypatch.setattr("src.orchestration.pipeline.retrieve", lambda *a, **k: [])
    provider = MagicMock()
    provider.classify_batch.side_effect = ValueError("id mismatch")
    provider.classify.return_value = {"primary_topic": "A", "topics": ["A"], "rationale": "x"}
    provider.assess_batch.side_effect = ValueError("id mismatch")
    provider.assess.return_value = {"overall_assessment": "LEGITIMATE_PRODUCT_FEEDBACK", "findings": [], "summary": "s"}

    pipeline = _make_pipeline(provider)
    results = pipeline.run_batch([_review("R1", "good product")])

    assert results["R1"]["assessment"]["overall_assessment"] == "LEGITIMATE_PRODUCT_FEEDBACK"
    provider.classify.assert_called_once()
    provider.assess.assert_called_once()


def test_batch_respects_configured_batch_sizes(monkeypatch):
    monkeypatch.setattr("src.orchestration.pipeline.retrieve", lambda *a, **k: [])
    provider = MagicMock()

    def classify_batch(items, taxonomy_labels=None):
        return {i["review_id"]: {"primary_topic": "A", "topics": ["A"], "rationale": "x"} for i in items}

    def assess_batch(items):
        return {i["review_id"]: {"overall_assessment": "LEGITIMATE_PRODUCT_FEEDBACK", "findings": [], "summary": "s"} for i in items}

    provider.classify_batch.side_effect = classify_batch
    provider.assess_batch.side_effect = assess_batch
    pipeline = _make_pipeline(provider)
    reviews = [_review(f"R{i}", "text") for i in range(5)]
    pipeline.run_batch(reviews, classify_batch_size=2, assess_batch_size=3)

    assert provider.classify_batch.call_count == 3  # ceil(5/2)
    assert provider.assess_batch.call_count == 2  # ceil(5/3)
