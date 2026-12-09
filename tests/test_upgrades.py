"""Unit tests cho nâng cấp 09/12/2026: tự lưu SJC, cảnh báo giá."""
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.price_alerts import (  # noqa: E402
    alert_send_key,
    evaluate_price_alerts,
    format_price_alert_message,
    pending_alert_sends,
)
from src.sjc_prices import (  # noqa: E402
    auto_save_live_sjc_quote,
    merge_live_sjc_quote,
    validate_sjc_quotes,
)

VN = ZoneInfo("Asia/Bangkok")


def make_frame():
    return validate_sjc_quotes(pd.DataFrame([{
        "Date": "2026-12-08",
        "Buy_VND_per_luong": 130_000_000,
        "Sell_VND_per_luong": 133_000_000,
        "Source": "CSV test",
    }]))


def make_live(day=9, buy=131_000_000, sell=134_000_000):
    return {
        "buy": float(buy),
        "sell": float(sell),
        "spread": float(sell - buy),
        "source": "PNJ test",
        "quote_time": None,
        "fetched_at": datetime(2026, 12, day, 9, 0, tzinfo=VN),
    }


def test_merge_adds_new_day():
    merged, changed = merge_live_sjc_quote(make_frame(), make_live())
    assert changed
    assert len(merged) == 2
    assert merged.iloc[-1]["Date"] == pd.Timestamp("2026-12-09")
    assert "Trực tiếp" in merged.iloc[-1]["Source"]


def test_merge_same_day_replaces_without_duplicate():
    frame = make_frame()
    merged, changed = merge_live_sjc_quote(frame, make_live(day=8))
    assert changed  # giá khác dòng đã lưu
    assert len(merged) == 1  # không trùng ngày


def test_merge_identical_is_unchanged():
    live = make_live(day=8, buy=130_000_000, sell=133_000_000)
    frame = validate_sjc_quotes(pd.DataFrame([{
        "Date": "2026-12-08",
        "Buy_VND_per_luong": 130_000_000,
        "Sell_VND_per_luong": 133_000_000,
        "Source": "Trực tiếp · PNJ test",
    }]))
    merged, changed = merge_live_sjc_quote(frame, live)
    assert not changed
    assert len(merged) == 1


def test_merge_none_live():
    frame = make_frame()
    merged, changed = merge_live_sjc_quote(frame, None)
    assert not changed
    assert merged is frame


def test_auto_save_writes_once(tmp_path):
    path = tmp_path / "sjc_prices.csv"
    merged, saved = auto_save_live_sjc_quote(make_frame(), make_live(), path)
    assert saved and path.exists()
    on_disk = validate_sjc_quotes(pd.read_csv(path))
    assert len(on_disk) == 2
    # Lần 2 với cùng giá: không ghi lại
    _, saved2 = auto_save_live_sjc_quote(merged, make_live(), path)
    assert not saved2


def test_auto_save_creates_from_empty(tmp_path):
    path = tmp_path / "sub" / "sjc_prices.csv"
    merged, saved = auto_save_live_sjc_quote(None, make_live(), path)
    assert saved and len(merged) == 1


def test_alerts_thresholds():
    alerts = evaluate_price_alerts(
        gold_price=2700.0, gold_upper=2600.0, gold_lower=2000.0,
        sjc_sell=130_000_000, sjc_upper=None, sjc_lower=140_000_000,
    )
    keys = {a["key"] for a in alerts}
    assert keys == {"gold_above", "sjc_below"}


def test_alerts_zero_threshold_disabled():
    assert evaluate_price_alerts(
        gold_price=2700.0, gold_upper=0, gold_lower=0,
    ) == []


def test_alert_send_key_and_pending():
    day = pd.Timestamp("2026-12-09").date()
    alerts = evaluate_price_alerts(gold_price=2700.0, gold_upper=2600.0)
    assert pending_alert_sends(alerts, set(), day) == alerts
    sent = {alert_send_key(alerts[0], day)}
    assert pending_alert_sends(alerts, sent, day) == []
    msg = format_price_alert_message(alerts)
    assert "CẢNH BÁO GIÁ VÀNG" in msg and "2,700" in msg


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
