"""Chỉ báo mô tả thị trường suy ra trực tiếp từ dữ liệu thật của app.

Module này chỉ chứa hàm thuần (không gọi mạng, không đọc/ghi file)
để giao diện hiển thị thêm bối cảnh quanh giá hiện tại:

- ``period_returns`` / ``price_position``: hiệu suất theo kỳ và vị
  thế giá đóng cửa mới nhất so với đỉnh/đáy 252 phiên và toàn bộ
  lịch sử đang có.
- ``sjc_premium_history``: chênh lệch (premium) giữa giá SJC giữa
  mua–bán trong lịch sử CSV và giá vàng thế giới quy đổi VND/lượng.
  Tỷ giá USD/VND được giữ cố định ở mức hiện tại do nơi gọi truyền
  vào (app không lưu lịch sử tỷ giá), nên chuỗi này phản ánh biến
  động tương đối giữa SJC và vàng thế giới, KHÔNG phải premium
  lịch sử đúng nghĩa theo tỷ giá từng ngày.
- ``rolling_accuracy_series``: độ chính xác lũy kế và độ chính xác
  lăn theo cửa sổ của các dự báo đã được chấm với giá thực tế.

Mọi con số đều tính từ dữ liệu đầu vào; thiếu dữ liệu thì hàm trả
về cấu trúc rỗng/None thay vì tự tạo số.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.sjc_prices import international_equivalent_vnd_per_luong

DEFAULT_HORIZONS = (5, 21, 63, 126, 252)
HORIZON_LABELS = {
    5: "1 tuần (5 phiên)",
    21: "1 tháng (21 phiên)",
    63: "3 tháng (63 phiên)",
    126: "6 tháng (126 phiên)",
    252: "1 năm (252 phiên)",
}


def _clean_close_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa khung giá: cột Date/Close hợp lệ, sắp xếp tăng dần."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Date", "Close"])
    work = frame[["Date", "Close"]].copy()
    work["Date"] = pd.to_datetime(work["Date"], errors="coerce")
    work["Close"] = pd.to_numeric(work["Close"], errors="coerce")
    work = work.dropna(subset=["Date", "Close"])
    work = work[work["Close"] > 0]
    return (
        work.sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )


def period_returns(
    frame: pd.DataFrame,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> list[dict]:
    """Lợi suất đóng cửa theo từng kỳ (số phiên) tính đến phiên mới nhất.

    Kỳ nào dài hơn dữ liệu hiện có sẽ bị bỏ qua thay vì ngoại suy.
    """
    work = _clean_close_frame(frame)
    results: list[dict] = []
    if len(work) < 2:
        return results
    latest = work.iloc[-1]
    for horizon in horizons:
        if horizon <= 0 or len(work) <= horizon:
            continue
        base = work.iloc[-1 - horizon]
        results.append(
            {
                "sessions": int(horizon),
                "label": HORIZON_LABELS.get(horizon, f"{horizon} phiên"),
                "return_pct": float(
                    (latest["Close"] / base["Close"] - 1) * 100
                ),
                "from_date": base["Date"],
                "to_date": latest["Date"],
                "from_close": float(base["Close"]),
                "to_close": float(latest["Close"]),
            }
        )
    return results


def price_position(
    frame: pd.DataFrame,
    window: int = 252,
) -> dict | None:
    """Vị thế giá đóng cửa mới nhất so với đỉnh/đáy cửa sổ và lịch sử.

    Trả về None khi không có dữ liệu giá hợp lệ. ``percentile_full``
    là tỷ lệ phiên trong toàn bộ lịch sử có giá đóng cửa thấp hơn
    hoặc bằng giá mới nhất (0–100).
    """
    work = _clean_close_frame(frame)
    if work.empty:
        return None
    window = max(1, int(window))
    recent = work.tail(window).reset_index(drop=True)
    latest_close = float(work.iloc[-1]["Close"])
    high_idx = int(recent["Close"].idxmax())
    low_idx = int(recent["Close"].idxmin())
    window_high = float(recent.loc[high_idx, "Close"])
    window_low = float(recent.loc[low_idx, "Close"])
    percentile = float((work["Close"] <= latest_close).mean() * 100)
    return {
        "latest_close": latest_close,
        "latest_date": work.iloc[-1]["Date"],
        "window_sessions": int(len(recent)),
        "window_high": window_high,
        "window_high_date": recent.loc[high_idx, "Date"],
        "window_low": window_low,
        "window_low_date": recent.loc[low_idx, "Date"],
        "distance_from_high_pct": float(
            (latest_close / window_high - 1) * 100
        ),
        "distance_from_low_pct": float(
            (latest_close / window_low - 1) * 100
        ),
        "sessions_since_high": int(len(recent) - 1 - high_idx),
        "sessions_since_low": int(len(recent) - 1 - low_idx),
        "percentile_full": percentile,
        "history_sessions": int(len(work)),
    }


def sjc_premium_history(
    sjc_frame: pd.DataFrame,
    gold_frame: pd.DataFrame,
    usd_vnd: float,
) -> pd.DataFrame:
    """Premium SJC theo ngày trong lịch sử CSV, tỷ giá giữ cố định.

    Mỗi ngày SJC được ghép với giá đóng cửa vàng thế giới của phiên
    gần nhất không muộn hơn ngày đó (merge_asof hướng lùi). Ngày SJC
    trước phiên vàng đầu tiên bị loại. ``usd_vnd`` là tỷ giá hiện tại
    do nơi gọi truyền vào; xem lưu ý ở docstring module.
    """
    columns = [
        "Date",
        "sjc_mid_vnd",
        "gold_close_usd",
        "equivalent_vnd",
        "premium_vnd",
        "premium_pct",
    ]
    if sjc_frame is None or sjc_frame.empty:
        return pd.DataFrame(columns=columns)
    fx = float(usd_vnd)
    if not np.isfinite(fx) or fx <= 0:
        raise ValueError("Tỷ giá USD/VND phải lớn hơn 0.")

    sjc = sjc_frame.copy()
    sjc["Date"] = pd.to_datetime(sjc["Date"], errors="coerce")
    for col in ("Buy_VND_per_luong", "Sell_VND_per_luong"):
        sjc[col] = pd.to_numeric(sjc[col], errors="coerce")
    sjc = sjc.dropna(
        subset=["Date", "Buy_VND_per_luong", "Sell_VND_per_luong"]
    )
    sjc = sjc[
        (sjc["Buy_VND_per_luong"] > 0) & (sjc["Sell_VND_per_luong"] > 0)
    ].sort_values("Date")
    gold = _clean_close_frame(gold_frame)
    if sjc.empty or gold.empty:
        return pd.DataFrame(columns=columns)

    sjc["sjc_mid_vnd"] = (
        sjc["Buy_VND_per_luong"] + sjc["Sell_VND_per_luong"]
    ) / 2
    merged = pd.merge_asof(
        sjc[["Date", "sjc_mid_vnd"]],
        gold.rename(columns={"Close": "gold_close_usd"}),
        on="Date",
        direction="backward",
    ).dropna(subset=["gold_close_usd"])
    if merged.empty:
        return pd.DataFrame(columns=columns)
    merged["equivalent_vnd"] = merged["gold_close_usd"].map(
        lambda close: international_equivalent_vnd_per_luong(close, fx)
    )
    merged["premium_vnd"] = merged["sjc_mid_vnd"] - merged["equivalent_vnd"]
    merged["premium_pct"] = (
        merged["sjc_mid_vnd"] / merged["equivalent_vnd"] - 1
    ) * 100
    return merged[columns].reset_index(drop=True)


def rolling_accuracy_series(
    resolved_history: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """Độ chính xác lũy kế và lăn (cửa sổ ``window`` dự báo gần nhất).

    Đầu vào là lịch sử dự báo đã chấm (có ``forecast_date``,
    ``predicted_direction``, ``actual_direction``). Giai đoạn đầu
    chưa đủ ``window`` dự báo thì cửa sổ lăn dùng số dự báo hiện có
    (cột ``rolling_n`` cho biết mẫu số thật).
    """
    columns = [
        "forecast_date",
        "correct",
        "cumulative_accuracy_pct",
        "rolling_accuracy_pct",
        "rolling_n",
    ]
    if resolved_history is None or resolved_history.empty:
        return pd.DataFrame(columns=columns)
    work = resolved_history.copy()
    work["forecast_date"] = pd.to_datetime(
        work["forecast_date"], errors="coerce"
    )
    work = work.dropna(
        subset=[
            "forecast_date",
            "predicted_direction",
            "actual_direction",
        ]
    ).sort_values("forecast_date")
    if work.empty:
        return pd.DataFrame(columns=columns)
    window = max(1, int(window))
    correct = (
        work["predicted_direction"].astype(int)
        == work["actual_direction"].astype(int)
    ).astype(float)
    result = pd.DataFrame(
        {
            "forecast_date": work["forecast_date"].to_numpy(),
            "correct": correct.to_numpy(),
        }
    )
    result["cumulative_accuracy_pct"] = (
        result["correct"].expanding().mean() * 100
    )
    rolling = result["correct"].rolling(window=window, min_periods=1)
    result["rolling_accuracy_pct"] = rolling.mean() * 100
    result["rolling_n"] = rolling.count().astype(int)
    return result[columns].reset_index(drop=True)
