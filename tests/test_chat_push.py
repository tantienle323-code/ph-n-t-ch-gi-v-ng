"""Unit tests cho MVP tích hợp 10/12/2026: src/chat_push.py.

Mock HTTP ở tầng requests.post của module chat_push: kiểm tra
đúng hợp đồng API với app Chat (URL, header X-Bot-Secret,
JSON body) và triết lý không ném exception khi phía Chat lỗi.
"""
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.chat_push as chat_push  # noqa: E402
from src.price_alerts import evaluate_price_alerts  # noqa: E402


class FakeResponse:
    def __init__(self, ok=True, status_code=200):
        self.ok = ok
        self.status_code = status_code


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("GOLD_BOT_SECRET", "test-secret-123")
    # Dấu '/' cuối có chủ ý: module phải tự bỏ khi ghép URL.
    monkeypatch.setenv("CHAT_API_URL", "http://chat.local:9000/")
    return monkeypatch


def capture_post(monkeypatch, response=None, error=None):
    calls = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.update(url=url, json=json, headers=headers, timeout=timeout)
        if error is not None:
            raise error
        return response if response is not None else FakeResponse()

    monkeypatch.setattr(chat_push.requests, "post", fake_post)
    return calls


def test_push_success_sends_contract(configured, monkeypatch):
    calls = capture_post(monkeypatch)
    ok = chat_push.push_gold_signal("alert", "Tiêu đề", "Nội dung")
    assert ok is True
    assert calls["url"] == "http://chat.local:9000/api/bot/gold-signal"
    assert calls["headers"] == {"X-Bot-Secret": "test-secret-123"}
    assert calls["json"] == {
        "type": "alert",
        "title": "Tiêu đề",
        "body": "Nội dung",
        "room": "gold-signals",
        "source": "gold-app",
    }
    assert calls["timeout"]


def test_push_default_url_when_env_missing(monkeypatch):
    monkeypatch.setenv("GOLD_BOT_SECRET", "s3cr3t")
    monkeypatch.delenv("CHAT_API_URL", raising=False)
    calls = capture_post(monkeypatch)
    assert chat_push.push_gold_signal("price", "t", "b") is True
    assert calls["url"] == "http://127.0.0.1:8000/api/bot/gold-signal"


def test_push_missing_secret_returns_false_without_call(monkeypatch):
    monkeypatch.delenv("GOLD_BOT_SECRET", raising=False)
    calls = capture_post(monkeypatch)
    assert chat_push.is_chat_push_configured() is False
    assert chat_push.push_gold_signal("alert", "t", "b") is False
    assert calls == {}  # không gọi HTTP khi chưa có secret


def test_push_network_error_returns_false(configured, monkeypatch):
    capture_post(monkeypatch, error=requests.ConnectionError("down"))
    assert chat_push.push_gold_signal("alert", "t", "b") is False


def test_push_http_error_returns_false(configured, monkeypatch):
    capture_post(monkeypatch, response=FakeResponse(ok=False, status_code=401))
    assert chat_push.push_gold_signal("alert", "t", "b") is False


def test_push_invalid_type_returns_false(configured, monkeypatch):
    calls = capture_post(monkeypatch)
    assert chat_push.push_gold_signal("spam", "t", "b") is False
    assert calls == {}


def test_build_price_alert_signal_reuses_alert_format():
    alerts = evaluate_price_alerts(gold_price=2700.0, gold_upper=2600.0)
    signal = chat_push.build_price_alert_signal(alerts)
    assert signal["type"] == "alert"
    assert signal["room"] == "gold-signals"
    assert signal["source"] == "gold-app"
    assert "CẢNH BÁO GIÁ VÀNG" in signal["body"] and "2,700" in signal["body"]


def test_push_price_alerts_empty_is_false(configured, monkeypatch):
    calls = capture_post(monkeypatch)
    assert chat_push.push_price_alerts([]) is False
    assert calls == {}


def test_build_forecast_signal_contents():
    signal = chat_push.build_forecast_signal(
        current_price=3515.4,
        direction="TĂNG",
        probability=65.1,
        expected_close=3515.4,
        lower_close=3400.0,
        upper_close=3630.0,
        return_is_baseline=True,
    )
    assert signal["type"] == "forecast"
    assert "TĂNG" in signal["title"]
    assert "$3,515.40" in signal["body"]
    assert "baseline No change" in signal["body"]
    assert "không phải khuyến nghị đầu tư" in signal["body"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
