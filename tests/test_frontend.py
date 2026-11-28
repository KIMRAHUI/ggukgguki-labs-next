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


def test_restore_chat_state_creates_new_session_when_empty(frontend_app):
    sid, hist, ci_hist, ci_val = frontend_app._restore_chat_state(
        {"session_id": "", "history": []}
    )
    assert sid
    assert hist == []
    assert ci_hist == []
    assert ci_val == []


def test_restore_chat_state_restores_saved_session_and_history(frontend_app):
    prev_hist = [
        {"role": "user", "content": "꾹하"},
        {"role": "assistant", "content": "안녕하세요!"},
    ]
    sid, hist, ci_hist, ci_val = frontend_app._restore_chat_state(
        {"session_id": "saved-sid-123", "history": prev_hist}
    )
    assert sid == "saved-sid-123"
    assert hist == prev_hist
    assert ci_hist == prev_hist
    assert ci_val == prev_hist


def test_with_browser_persistence_skips_loading_and_appends_turn(frontend_app):
    def fake_ui_chat(message, history, session_id):
        yield frontend_app.BOUNCE_DOTS_HTML
        yield "안녕하세요! 무엇을 도와드릴까요?"

    wrapped = frontend_app.with_browser_persistence(fake_ui_chat)
    prev = {
        "session_id": "sid-1",
        "history": [
            {"role": "user", "content": "꾹하"},
            {"role": "assistant", "content": "반가워요"},
        ],
    }
    outputs = list(wrapped("안녕", [], "sid-1", prev))
    assert len(outputs) == 2
    # 첫 yield(로딩 스피너)는 기존 저장 기록을 그대로 유지한다
    assert outputs[0] == (frontend_app.BOUNCE_DOTS_HTML, prev)
    # 두 번째 yield(최종 답변)는 이번 턴을 누적해 BrowserState에 저장한다
    reply, saved = outputs[1]
    assert reply == "안녕하세요! 무엇을 도와드릴까요?"
    assert saved["session_id"] == "sid-1"
    assert len(saved["history"]) == 4
    assert saved["history"][-2] == {"role": "user", "content": "안녕"}
    assert saved["history"][-1] == {
        "role": "assistant",
        "content": "안녕하세요! 무엇을 도와드릴까요?",
    }


def test_view_visibility_keeps_chat_or_defaults_to_landing(frontend_app):
    assert frontend_app._view_visibility("chat") == (False, True)
    assert frontend_app._view_visibility("landing") == (True, False)
    assert frontend_app._view_visibility(None) == (True, False)


def test_resolve_tab_keeps_valid_engine_or_falls_back(frontend_app):
    assert frontend_app._resolve_tab("final_writer") == "final_writer"
    assert frontend_app._resolve_tab("final") == "final"
    assert frontend_app._resolve_tab("unknown") == frontend_app.ENGINES[0][0]
    assert frontend_app._resolve_tab(None) == frontend_app.ENGINES[0][0]
