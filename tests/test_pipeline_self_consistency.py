from unittest.mock import MagicMock
from src.orchestration.pipeline import ReviewPipeline
from src.schemas import Review


def _make_review():
    return Review(review_id="T1", product_id="P1", product_title="Widget",
                  review_text="Great product.", rating=5, source_platform="Test")


def _make_pipeline_with_provider(provider, mode):
    pipeline = ReviewPipeline.__new__(ReviewPipeline)
    pipeline.provider = provider
    pipeline.mode = mode
    pipeline.session_id = ""
    pipeline.api_key = None
    pipeline.embedding_model = None
    return pipeline


def test_consistent_repeat_call_stays_pass(monkeypatch):
    provider = MagicMock()
    provider.classify.return_value = {"primary_topic": "OTHER", "topics": ["OTHER"], "rationale": "x"}
    same = {"overall_assessment": "LEGITIMATE_PRODUCT_FEEDBACK", "findings": [], "summary": "s"}
    provider.assess.return_value = same
    monkeypatch.setattr("src.orchestration.pipeline.retrieve", lambda *a, **k: [])

    pipeline = _make_pipeline_with_provider(provider, "gemini")
    result = pipeline.run(_make_review())

    assert result["validation"]["status"] == "PASS"
    assert result["validation"]["self_consistency_checked"] is True
    assert provider.assess.call_count == 2


def test_disagreeing_repeat_call_forces_human_review(monkeypatch):
    provider = MagicMock()
    provider.classify.return_value = {"primary_topic": "OTHER", "topics": ["OTHER"], "rationale": "x"}
    first = {"overall_assessment": "LEGITIMATE_PRODUCT_FEEDBACK", "findings": [], "summary": "s1"}
    second = {"overall_assessment": "POTENTIAL_VIOLATION", "findings": [], "summary": "s2"}
    provider.assess.side_effect = [first, second]
    monkeypatch.setattr("src.orchestration.pipeline.retrieve", lambda *a, **k: [])

    pipeline = _make_pipeline_with_provider(provider, "gemini")
    result = pipeline.run(_make_review())

    assert result["validation"]["status"] == "NEEDS_HUMAN_REVIEW"
    assert "Self-consistency check disagreed" in " ".join(result["validation"]["errors"])


def test_demo_mode_skips_second_call(monkeypatch):
    provider = MagicMock()
    provider.classify.return_value = {"primary_topic": "OTHER", "topics": ["OTHER"], "rationale": "x"}
    provider.assess.return_value = {"overall_assessment": "LEGITIMATE_PRODUCT_FEEDBACK", "findings": [], "summary": "s"}
    monkeypatch.setattr("src.orchestration.pipeline.retrieve", lambda *a, **k: [])

    pipeline = _make_pipeline_with_provider(provider, "demo")
    result = pipeline.run(_make_review())

    assert provider.assess.call_count == 1
    assert result["validation"]["self_consistency_checked"] is False
