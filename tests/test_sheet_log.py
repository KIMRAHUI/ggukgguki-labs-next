import pytest

from common import sheet_log


class _FakeResponse:
    def __init__(self, payload: dict, status_error: Exception | None = None):
        self._payload = payload
        self._status_error = status_error

    def raise_for_status(self) -> None:
        if self._status_error is not None:
            raise self._status_error

    def json(self) -> dict:
        return self._payload


@pytest.mark.parametrize(
    "url, secret",
    [
        ("", "dummy-secret"),
        ("   ", "dummy-secret"),
        ("ftp://example.com/exec", "dummy-secret"),
        ("example.com/exec", "dummy-secret"),
        ("https://example.com/exec", ""),
        ("https://example.com/exec", "   "),
    ],
)
def test_skips_request_when_env_invalid(monkeypatch, url, secret):
    monkeypatch.setenv("SHEET_WEBHOOK_URL", url)
    monkeypatch.setenv("SHEET_SECRET", secret)

    called = False

    def fake_post(*args, **kwargs):
        nonlocal called
        called = True
        return _FakeResponse({"ok": True})

    monkeypatch.setattr(sheet_log.httpx2, "post", fake_post)

    assert sheet_log.log_experiment(name="exp1") is False
    assert called is False


def test_posts_and_returns_true_on_success(monkeypatch):
    monkeypatch.setenv("SHEET_WEBHOOK_URL", "https://example.com/exec")
    monkeypatch.setenv("SHEET_SECRET", "dummy-secret")

    captured = {}

    def fake_post(url, *, json, timeout, follow_redirects):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        captured["follow_redirects"] = follow_redirects
        return _FakeResponse({"ok": True, "tab": "Sheet1", "row": 7})

    monkeypatch.setattr(sheet_log.httpx2, "post", fake_post)

    ok = sheet_log.log_experiment(
        name="exp_ok",
        memo="테스트 메모",
        metrics={"hit_rate": 0.8},
        params={"top_k": 5},
        author="tester",
        tab="Sheet1",
    )

    assert ok is True
    assert captured["url"] == "https://example.com/exec"
    assert captured["follow_redirects"] is True
    assert captured["json"]["secret"] == "dummy-secret"
    assert captured["json"]["tab"] == "Sheet1"
    assert captured["json"]["row"]["name"] == "exp_ok"
    assert captured["json"]["row"]["experiment"] == "top_k=5"
    assert captured["json"]["row"]["hit_rate"] == 0.8


@pytest.mark.parametrize(
    "behavior",
    [
        "network_error",
        "http_error",
        "server_not_ok",
    ],
)
def test_returns_false_without_raising_on_failure(monkeypatch, behavior):
    monkeypatch.setenv("SHEET_WEBHOOK_URL", "https://example.com/exec")
    monkeypatch.setenv("SHEET_SECRET", "dummy-secret")

    def fake_post(*args, **kwargs):
        if behavior == "network_error":
            raise RuntimeError("connection failed")
        if behavior == "http_error":
            return _FakeResponse({}, status_error=RuntimeError("500 error"))
        return _FakeResponse({"ok": False, "error": "invalid"})

    monkeypatch.setattr(sheet_log.httpx2, "post", fake_post)

    assert sheet_log.log_experiment(name="exp_fail") is False
