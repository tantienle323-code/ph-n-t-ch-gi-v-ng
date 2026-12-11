"""Test cho src/market_insights.py (nâng cấp 11/12/2026)."""
import pandas as pd
import pytest

from src.market_insights import (
    period_returns,
    price_position,
    rolling_accuracy_series,
    sjc_premium_history,
)
from src.sjc_prices import international_equivalent_vnd_per_luong


def _gold_frame(closes, start="2026-01-01"):
    return pd.DataFrame(
        {
            "Date": pd.date_range(start, periods=len(closes), freq="D"),
            "Close": closes,
        }
    )


def test_period_returns_computes_each_horizon():
    frame = _gold_frame([100.0] * 10 + [110.0])
    results = period_returns(frame, horizons=(5, 10, 50))
    assert [r["sessions"] for r in results] == [5, 10]
    assert results[0]["return_pct"] == pytest.approx(10.0)
    assert results[0]["from_close"] == 100.0
    assert results[0]["to_close"] == 110.0


def test_period_returns_empty_when_not_enough_data():
    assert period_returns(_gold_frame([100.0])) == []
    assert period_returns(pd.DataFrame()) == []


def test_price_position_high_low_percentile():
    frame = _gold_frame([100.0, 120.0, 90.0, 110.0])
    pos = price_position(frame, window=252)
    assert pos["latest_close"] == 110.0
    assert pos["window_high"] == 120.0
    assert pos["window_low"] == 90.0
    assert pos["distance_from_high_pct"] == pytest.approx(
        (110.0 / 120.0 - 1) * 100
    )
    assert pos["distance_from_low_pct"] == pytest.approx(
        (110.0 / 90.0 - 1) * 100
    )
    assert pos["sessions_since_high"] == 2
    assert pos["sessions_since_low"] == 1
    # 3/4 phiên có Close <= 110
    assert pos["percentile_full"] == pytest.approx(75.0)
    assert pos["window_sessions"] == 4


def test_price_position_window_limits_recent_range():
    frame = _gold_frame([200.0, 100.0, 110.0])
    pos = price_position(frame, window=2)
    assert pos["window_high"] == 110.0
    assert pos["window_sessions"] == 2
    assert pos["history_sessions"] == 3


def test_price_position_none_when_empty():
    assert price_position(pd.DataFrame()) is None


def test_sjc_premium_history_merges_asof_and_computes():
    gold = _gold_frame([2000.0, 2100.0], start="2026-01-01")
    sjc = pd.DataFrame(
        {
            # Ngày thứ hai không có phiên vàng riêng -> ghép phiên trước
            "Date": pd.to_datetime(["2026-01-01", "2026-01-03"]),
            "Buy_VND_per_luong": [70_000_000.0, 72_000_000.0],
            "Sell_VND_per_luong": [72_000_000.0, 74_000_000.0],
        }
    )
    result = sjc_premium_history(sjc, gold, usd_vnd=25_000.0)
    assert len(result) == 2
    assert result.iloc[0]["sjc_mid_vnd"] == 71_000_000.0
    assert result.iloc[1]["gold_close_usd"] == 2100.0
    expected_eq = international_equivalent_vnd_per_luong(2000.0, 25_000.0)
    assert result.iloc[0]["equivalent_vnd"] == pytest.approx(expected_eq)
    assert result.iloc[0]["premium_vnd"] == pytest.approx(
        71_000_000.0 - expected_eq
    )
    assert result.iloc[0]["premium_pct"] == pytest.approx(
        (71_000_000.0 / expected_eq - 1) * 100
    )


def test_sjc_premium_history_rejects_bad_fx_and_empty():
    gold = _gold_frame([2000.0])
    sjc = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-01-01"]),
            "Buy_VND_per_luong": [70_000_000.0],
            "Sell_VND_per_luong": [72_000_000.0],
        }
    )
    with pytest.raises(ValueError):
        sjc_premium_history(sjc, gold, usd_vnd=0)
    assert sjc_premium_history(pd.DataFrame(), gold, 25_000.0).empty


def test_rolling_accuracy_series_cumulative_and_window():
    history = pd.DataFrame(
        {
            "forecast_date": pd.date_range(
                "2026-01-01", periods=4, freq="D"
            ),
            "predicted_direction": [1, 1, 0, 1],
            "actual_direction": [1, 0, 0, 1],
        }
    )
    result = rolling_accuracy_series(history, window=2)
    assert result["correct"].tolist() == [1.0, 0.0, 1.0, 1.0]
    assert result["cumulative_accuracy_pct"].iloc[-1] == pytest.approx(75.0)
    # Cửa sổ 2 dự báo gần nhất: (1+1)/2
    assert result["rolling_accuracy_pct"].iloc[-1] == pytest.approx(100.0)
    assert result["rolling_n"].tolist() == [1, 2, 2, 2]


def test_rolling_accuracy_series_empty():
    assert rolling_accuracy_series(pd.DataFrame()).empty
