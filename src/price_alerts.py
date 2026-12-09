"""Cảnh báo giá theo ngưỡng do người dùng tự đặt (nâng cấp 09/12/2026).

Module thuần logic, không phụ thuộc Streamlit: app.py truyền
ngưỡng và giá hiện tại vào, module cho biết ngưỡng nào đang bị
vượt và có nên gửi Telegram hay không. Nhờ vậy logic chống
spam được kiểm thử bằng unit test mà không cần chạy dashboard.

Chống spam: khóa gửi là (loại giá, hướng ngưỡng, ngày) — mỗi
ngưỡng chỉ gửi Telegram tối đa 1 lần mỗi ngày cho tới khi giá
quay lại phía an toàn của ngưỡng (khi đó khóa được mở lại để
lần vượt sau được gửi tiếp). Trạng thái khóa do app lưu trong
st.session_state và truyền vào qua tham số sent_keys.
"""
from __future__ import annotations

import pandas as pd

# Mỗi cảnh báo là một dict:
# {"key", "label", "direction": "above"|"below", "threshold", "price"}
def evaluate_price_alerts(
    *,
    gold_price: float | None = None,
    gold_upper: float | None = None,
    gold_lower: float | None = None,
    sjc_sell: float | None = None,
    sjc_upper: float | None = None,
    sjc_lower: float | None = None,
) -> list[dict]:
    """Trả về danh sách ngưỡng đang bị vượt (rỗng nếu không có)."""
    checks = [
        ("gold_above", "GC=F vượt lên trên", "above", gold_price, gold_upper,
         "USD/oz"),
        ("gold_below", "GC=F giảm xuống dưới", "below", gold_price, gold_lower,
         "USD/oz"),
        ("sjc_above", "SJC bán ra vượt lên trên", "above", sjc_sell, sjc_upper,
         "₫/lượng"),
        ("sjc_below", "SJC bán ra giảm xuống dưới", "below", sjc_sell, sjc_lower,
         "₫/lượng"),
    ]
    alerts = []
    for key, label, direction, price, threshold, unit in checks:
        if price is None or threshold is None or threshold <= 0:
            continue
        if not pd.notna(price) or not pd.notna(threshold):
            continue
        breached = price >= threshold if direction == "above" else price <= threshold
        if breached:
            alerts.append({
                "key": key,
                "label": label,
                "direction": direction,
                "threshold": float(threshold),
                "price": float(price),
                "unit": unit,
            })
    return alerts


def alert_send_key(alert: dict, day) -> str:
    """Khóa chống gửi lặp: 1 khóa cho mỗi ngưỡng trong mỗi ngày."""
    return f"{alert['key']}:{day.isoformat()}"


def pending_alert_sends(
    alerts: list[dict],
    sent_keys,
    day,
) -> list[dict]:
    """Lọc ra các cảnh báo chưa gửi Telegram trong ngày hôm nay."""
    return [
        alert for alert in alerts
        if alert_send_key(alert, day) not in sent_keys
    ]


def format_price_alert_message(alerts: list[dict]) -> str:
    """Nội dung tin Telegram cho cảnh báo giá (không tự gửi)."""
    lines = ["CẢNH BÁO GIÁ VÀNG THEO NGƯỠNG BẠN ĐẶT"]
    for alert in alerts:
        lines.append(
            f"- {alert['label']} {alert['threshold']:,.0f} {alert['unit']}: "
            f"hiện tại {alert['price']:,.0f} {alert['unit']}"
        )
    lines.append("Chỉ mang tính tham khảo, không phải khuyến nghị đầu tư.")
    return "\n".join(lines)
