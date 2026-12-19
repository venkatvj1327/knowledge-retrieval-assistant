"""Key loading, provider selection and the OpenRouter transport (no network, no real key)."""
import io
import json
import socket
import urllib.error
import urllib.request

import pytest

from app.config import parse_env_file
from app.generation import OpenRouterLLM, StubLLM, make_llm


def test_parse_env_file_handles_comments_quotes_and_blanks(tmp_path):
    f = tmp_path / ".env"
    f.write_text('# comment\n\nOPENROUTER_API_KEY="abc123"\nexport STRONG_MODEL=anthropic/claude-sonnet-5.5\n'
                 "EMPTY=\nnot a pair\n", encoding="utf-8")
    assert parse_env_file(f) == {"OPENROUTER_API_KEY": "abc123",
                                 "STRONG_MODEL": "anthropic/claude-sonnet-5.5", "EMPTY": ""}


def test_parse_env_file_missing_file_is_empty(tmp_path):
    assert parse_env_file(tmp_path / "nope.env") == {}


def test_auto_picks_openrouter_only_when_key_present(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert make_llm("auto", 6, 400, 0.0).name == "openrouter"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert isinstance(make_llm("auto", 6, 400, 0.0), StubLLM)


def test_openrouter_without_key_fails_with_guidance(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        make_llm("openrouter", 6, 400, 0.0)


def test_default_transport_parses_reply(monkeypatch):
    body = {"choices": [{"message": {"content": "  Hold 15 seconds. [S1]  "}}]}

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["auth"], seen["timeout"] = req.full_url, req.get_header("Authorization"), timeout
        seen["body"] = json.loads(req.data.decode())
        return FakeResp(json.dumps(body).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = OpenRouterLLM(timeout_s=9, max_tokens=50, temperature=0.0, api_key="test-key")
    assert llm.complete("anthropic/claude-haiku-5.5", "sys", "usr") == "Hold 15 seconds. [S1]"
    assert seen["url"].endswith("/api/v1/chat/completions")
    assert seen["auth"] == "Bearer test-key" and seen["timeout"] == 9
    assert seen["body"]["model"] == "anthropic/claude-haiku-5.5"
    assert seen["body"]["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]


def test_socket_timeout_maps_to_timeout_error(monkeypatch):
    def fake_urlopen(req, timeout):
        raise urllib.error.URLError(socket.timeout("timed out"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = OpenRouterLLM(timeout_s=1, max_tokens=50, temperature=0.0, api_key="test-key")
    with pytest.raises(TimeoutError):
        llm.complete("m", "s", "u")


def test_http_error_is_reported_without_the_key(monkeypatch):
    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error": "bad model"}'))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = OpenRouterLLM(timeout_s=1, max_tokens=50, temperature=0.0, api_key="sk-secret-value")
    with pytest.raises(RuntimeError, match="OpenRouter HTTP 401") as info:
        llm.complete("m", "s", "u")
    assert "sk-secret-value" not in str(info.value)
