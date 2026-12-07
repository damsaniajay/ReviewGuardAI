import json
from unittest.mock import patch, MagicMock
import pytest


def _make_response(payload):
    response = MagicMock()
    response.text = json.dumps(payload)
    return response


def test_classify_returns_parsed_json(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    import importlib
    import src.config as config_module
    importlib.reload(config_module)
    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_response(
            {"primary_topic": "SHIPPING", "topics": ["SHIPPING"], "rationale": "late delivery"}
        )
        mock_client_cls.return_value = mock_client

        from src.llm.gemini_provider import GeminiProvider
        provider = GeminiProvider()
        result = provider.classify("My package arrived two weeks late.")

        assert result["primary_topic"] == "SHIPPING"
        mock_client.models.generate_content.assert_called_once()


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    import importlib
    import src.config as config_module
    importlib.reload(config_module)
    import src.llm.gemini_provider as provider_module
    importlib.reload(provider_module)

    with pytest.raises(RuntimeError):
        provider_module.GeminiProvider()
