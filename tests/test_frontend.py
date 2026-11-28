import importlib
import sys
import types

import httpx2
import pytest


@pytest.fixture
def frontend_app(monkeypatch):
    if "gradio" not in sys.modules:
        monkeypatch.setitem(sys.modules, "gradio", types.ModuleType("gradio"))
    if "frontend.app" in sys.modules:
        return importlib.reload(sys.modules["frontend.app"])
    return importlib.import_module("frontend.app")


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self):
        return self

    def json(self) -> dict:
        return self._payload


def test_frontend_asset_and_css_paths_exist(frontend_app):
    assert frontend_app.CSS_PATH.is_file()
    assert frontend_app.PROGRESS_CSS_PATH.is_file()
    assert frontend_app.ASSETS_DIR.is_dir()
    assert (frontend_app.ASSETS_DIR / "logo.png").is_file()


def test_call_backend_sends_request_and_returns_answer(frontend_app, monkeypatch):
    monkeypatch.setattr(frontend_app, "BACKEND_URL", "http://backend:8000")
    monkeypatch.setattr(frontend_app, "X_API_KEY", "test-key")

    captured = {}

    def fake_post(*, url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse({"answer": "테스트 답변입니다."})

    monkeypatch.setattr(frontend_app.httpx2, "post", fake_post)

    result = frontend_app.call_backend("final", "sess-1", "질문 내용")

    assert result == "테스트 답변입니다."
    assert captured["url"] == "http://backend:8000/chat/"
    assert captured["headers"] == {"X-API-KEY": "test-key"}
    assert captured["json"] == {
        "engine_id": "final",
        "session_id": "sess-1",
        "message": "질문 내용",
    }


def test_make_chat_fn_empty_message_skips_backend(frontend_app, monkeypatch):
    called = False

    def fake_post(*args, **kwargs):
        nonlocal called
        called = True
        return _FakeResponse({"answer": "unused"})

    monkeypatch.setattr(frontend_app.httpx2, "post", fake_post)

    chat = frontend_app.make_chat_fn("final")
    assert chat("   ", [], "sess-1") == "질문을 입력해 주세요."
    assert called is False


def test_make_chat_fn_handles_http_status_error(frontend_app, monkeypatch):
    req = httpx2.Request("POST", "http://backend:8000/chat/")
    resp = httpx2.Response(401, json={"detail": "인증에 실패했습니다."}, request=req)

    def fake_post(*args, **kwargs):
        raise httpx2.HTTPStatusError("401", request=req, response=resp)

    monkeypatch.setattr(frontend_app.httpx2, "post", fake_post)

    chat = frontend_app.make_chat_fn("final")
    assert chat("안녕", [], "sess-1") == "인증에 실패했습니다."


def test_make_chat_fn_handles_read_timeout(frontend_app, monkeypatch):
    def fake_post(*args, **kwargs):
        raise httpx2.ReadTimeout("timed out")

    monkeypatch.setattr(frontend_app.httpx2, "post", fake_post)

    chat = frontend_app.make_chat_fn("final")
    assert (
        chat("안녕", [], "sess-1")
        == "답변이 오래 걸리고 있습니다. 잠시 후 다시 시도해 주세요."
    )


def test_make_chat_fn_handles_unexpected_exception(frontend_app, monkeypatch):
    def fake_post(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(frontend_app.httpx2, "post", fake_post)

    chat = frontend_app.make_chat_fn("final")
    assert (
        chat("안녕", [], "sess-1")
        == "서버 연결에 실패했습니다. 잠시 후 다시 시도해 주세요."
    )
