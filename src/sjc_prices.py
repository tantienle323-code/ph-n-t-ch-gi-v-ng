"""Validation and comparison helpers for user-supplied Vietnam SJC quotes.

No unofficial web scraping or synthetic prices are used. Quotes must come from
an explicitly identified source and include a quote date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SJC_COLUMNS = [
    "Date",
    "Buy_VND_per_luong",
    "Sell_VND_per_luong",
    "Source",
]

GRAMS_PER_TROY_OUNCE = 31.1034768
GRAMS_PER_LUONG = 37.5


def validate_sjc_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa và kiểm tra bảng giá SJC."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("File SJC chưa có dữ liệu báo giá.")

    required = {
        "Date",
        "Buy_VND_per_luong",
        "Sell_VND_per_luong",
    }

    missing = sorted(required.difference(frame.columns))

    if missing:
        raise ValueError(
            "Thiếu cột bắt buộc: " + ", ".join(missing)
        )

    result = frame.copy()

    result["Date"] = pd.to_datetime(
        result["Date"],
        errors="coerce",
    )

    for column in (
        "Buy_VND_per_luong",
        "Sell_VND_per_luong",
    ):
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    if "Source" not in result.columns:
        result["Source"] = "Nguồn do người dùng cung cấp"

    result["Source"] = (
        result["Source"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if result["Date"].isna().any():
        raise ValueError("Có ngày báo giá SJC không hợp lệ.")

    values = result[
        ["Buy_VND_per_luong", "Sell_VND_per_luong"]
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            "Giá mua/bán phải là số hữu hạn lớn hơn 0."
        )

    if (
        result["Sell_VND_per_luong"]
        < result["Buy_VND_per_luong"]
    ).any():
        raise ValueError(
            "Giá bán ra không được thấp hơn giá mua vào."
        )

    if (
        result["Date"] > pd.Timestamp.now().normalize()
    ).any():
        raise ValueError(
            "Ngày báo giá không được nằm trong tương lai."
        )

    if result["Source"].eq("").any():
        raise ValueError(
            "Mỗi báo giá cần ghi rõ nguồn tham chiếu."
        )

    result = (
        result[SJC_COLUMNS]
        .sort_values("Date")
        .drop_duplicates("Date", keep="last")
    )

    return result.reset_index(drop=True)


def international_equivalent_vnd_per_luong(
    gold_usd_per_troy_ounce: float,
    usd_vnd: float,
) -> float:
    """Quy đổi giá vàng USD/ounce sang VND/lượng theo lý thuyết."""
    gold = float(gold_usd_per_troy_ounce)
    fx = float(usd_vnd)

    if not np.isfinite(gold) or gold <= 0:
        raise ValueError(
            "Giá vàng thế giới phải lớn hơn 0."
        )

    if not np.isfinite(fx) or fx <= 0:
        raise ValueError(
            "Tỷ giá USD/VND phải lớn hơn 0."
        )

    return (
        gold
        * fx
        * GRAMS_PER_LUONG
        / GRAMS_PER_TROY_OUNCE
    )


def build_live_sjc_row(live: dict) -> pd.DataFrame:
    """Dựng 1 dòng lịch sử SJC từ báo giá trực tiếp (fetch_live_sjc).

    Ngày của dòng là ngày lấy giá theo giờ VN (fetched_at) — cùng
    quy ước với dòng "trực tiếp" mà Tab 4 vẫn gắn vào phần hiển
    thị. Nguồn được ghi rõ là trực tiếp kèm tên nguồn gốc.
    """
    fetched_at = live.get("fetched_at")
    if fetched_at is None:
        raise ValueError("Báo giá trực tiếp thiếu thời điểm lấy giá.")
    live_date = fetched_at.date() if hasattr(fetched_at, "date") else fetched_at
    return pd.DataFrame([{
        "Date": pd.Timestamp(live_date),
        "Buy_VND_per_luong": float(live["buy"]),
        "Sell_VND_per_luong": float(live["sell"]),
        "Source": f"Trực tiếp · {live['source']}",
    }])


def merge_live_sjc_quote(
    frame: pd.DataFrame | None,
    live: dict | None,
) -> tuple[pd.DataFrame | None, bool]:
    """Gộp báo giá trực tiếp vào lịch sử SJC, chống trùng theo ngày.

    validate_sjc_quotes đã sort theo Date và drop_duplicates
    keep="last", nên nếu ngày của báo giá trực tiếp đã có trong
    lịch sử thì dòng trực tiếp (nằm cuối khi concat) sẽ thay thế
    dòng cũ của ngày đó, không tạo dòng trùng.

    Trả về (khung đã gộp đã validate, có_thay_đổi_so_với_khung_gốc).
    live=None hoặc không hợp lệ -> trả khung gốc và False.
    """
    if live is None:
        return frame, False
    try:
        live_row = build_live_sjc_row(live)
        if frame is None or frame.empty:
            return validate_sjc_quotes(live_row), True
        merged = validate_sjc_quotes(
            pd.concat([frame, live_row], ignore_index=True)
        )
    except (ValueError, KeyError, TypeError):
        return frame, False

    try:
        original = validate_sjc_quotes(frame)
    except ValueError:
        return merged, True

    def _normalized(frame_in: pd.DataFrame) -> pd.DataFrame:
        out = frame_in.reset_index(drop=True).copy()
        for column in ("Buy_VND_per_luong", "Sell_VND_per_luong"):
            out[column] = out[column].astype(float)
        out["Date"] = out["Date"].astype(str)
        out["Source"] = out["Source"].astype(str)
        return out

    changed = not _normalized(merged).equals(_normalized(original))
    return merged, changed


def auto_save_live_sjc_quote(
    frame: pd.DataFrame | None,
    live: dict | None,
    path,
) -> tuple[pd.DataFrame | None, bool]:
    """Tự động lưu lịch sử SJC kèm báo giá trực tiếp khi có thay đổi.

    Chỉ ghi file khi merge_live_sjc_quote báo có thay đổi (ngày
    mới, hoặc giá của ngày hiện tại khác dòng đã lưu) — nhờ vậy
    fragment Tab 4 chạy lại mỗi 60 giây cũng không ghi lại file
    liên tục. Ghi qua atomic_output_path để không bao giờ để
    lại file CSV viết dở. Trả về (khung lịch sử hiệu lực, đã_lưu).
    """
    merged, changed = merge_live_sjc_quote(frame, live)
    if not changed or merged is None:
        return merged, False

    from src.atomic_files import atomic_output_path

    with atomic_output_path(path) as temporary_path:
        merged.to_csv(
            temporary_path, index=False, date_format="%Y-%m-%d"
        )
    return merged, True


def quote_comparison(
    frame: pd.DataFrame,
    gold_usd_per_ounce: float,
    usd_vnd: float,
) -> dict:
    """So sánh báo giá SJC mới nhất với giá quốc tế quy đổi."""
    quotes = validate_sjc_quotes(frame)
    latest = quotes.iloc[-1]

    equivalent = international_equivalent_vnd_per_luong(
        gold_usd_per_ounce,
        usd_vnd,
    )

    midpoint = (
        float(latest["Buy_VND_per_luong"])
        + float(latest["Sell_VND_per_luong"])
    ) / 2

    return {
        "date": latest["Date"],
        "buy": float(latest["Buy_VND_per_luong"]),
        "sell": float(latest["Sell_VND_per_luong"]),
        "source": str(latest["Source"]),
        "international_equivalent": equivalent,
        "midpoint_premium_vnd": midpoint - equivalent,
        "midpoint_premium_pct": (
            midpoint / equivalent - 1
        ) * 100,
        "spread_vnd": float(
            latest["Sell_VND_per_luong"]
            - latest["Buy_VND_per_luong"]
        ),
    }