"""Đẩy tín hiệu giá vàng sang app Chat Realtime (MVP tích hợp 10/12/2026).

Phía giá vàng là một "bot client": khi người dùng bật opt-in
trong app, các cảnh báo giá vượt ngưỡng và tín hiệu dự báo
được POST sang endpoint bot của app Chat, nơi chúng xuất hiện
như tin nhắn của tài khoản Bot Giá Vàng trong phòng
"gold-signals" cho cả nhóm cùng thảo luận.

Hợp đồng API (hai phía đã chốt, không tự đổi):
- POST {CHAT_API_URL}/api/bot/gold-signal
  (mặc định CHAT_API_URL=http://127.0.0.1:8000)
- Header: X-Bot-Secret: <env GOLD_BOT_SECRET> — phải khớp
  BOT_SECRET cấu hình ở phía app Chat.
- JSON: {"type": "price"|"forecast"|"alert", "title": str,
  "body": str, "room": "gold-signals", "source": "gold-app"}

Triết lý lỗi giống src/fx_live.py: module này KHÔNG bao giờ
ném exception ra ngoài. App Chat tắt, sai secret hay mạng lỗi
thì các hàm đẩy trả False để giao diện báo nhẹ một dòng, phần
còn lại của dashboard vẫn chạy bình thường.
"""
from __future__ import annotations

import os

import requests

from src.price_alerts import format_price_alert_message

DEFAULT_CHAT_API_URL = "http://127.0.0.1:8000"
DEFAULT_ROOM = "gold-signals"
SIGNAL_TYPES = ("price", "forecast", "alert")


def get_chat_api_url() -> str:
    """Base URL của app Chat (env CHAT_API_URL, bỏ '/' cuối)."""
    return (os.getenv("CHAT_API_URL") or DEFAULT_CHAT_API_URL).rstrip("/")


def get_bot_secret() -> str | None:
    """Khóa bí mật dùng chung hai phía; None nếu chưa cấu hình."""
    return os.getenv("GOLD_BOT_SECRET") or None


def is_chat_push_configured() -> bool:
    """True khi đã đặt GOLD_BOT_SECRET (điều kiện cần để đẩy)."""
    return get_bot_secret() is not None


def push_gold_signal(
    signal_type: str,
    title: str,
    body: str,
    room: str = DEFAULT_ROOM,
    timeout: float = 5.0,
) -> bool:
    """Đẩy một tín hiệu sang phòng chat. True nếu phía Chat nhận.

    Không ném exception: thiếu secret, type không hợp lệ, lỗi
    mạng hay HTTP != 2xx đều trả False.
    """
    if signal_type not in SIGNAL_TYPES:
        return False
    secret = get_bot_secret()
    if not secret:
        return False
    payload = {
        "type": signal_type,
        "title": title,
        "body": body,
        "room": room or DEFAULT_ROOM,
        "source": "gold-app",
    }
    try:
        response = requests.post(
            f"{get_chat_api_url()}/api/bot/gold-signal",
            json=payload,
            headers={"X-Bot-Secret": secret},
            timeout=timeout,
        )
    except Exception:  # requests.RequestException và mọi lỗi mạng khác
        return False
    return bool(getattr(response, "ok", False))


def build_price_alert_signal(alerts: list[dict]) -> dict:
    """Đóng gói cảnh báo giá vượt ngưỡng thành tín hiệu 'alert'.

    Nội dung body tái dùng format_price_alert_message của
    src/price_alerts.py để tin trong chat khớp tin Telegram.
    """
    return {
        "type": "alert",
        "title": "Cảnh báo giá vàng vượt ngưỡng",
        "body": format_price_alert_message(alerts),
        "room": DEFAULT_ROOM,
        "source": "gold-app",
    }


def push_price_alerts(alerts: list[dict]) -> bool:
    """Đẩy danh sách cảnh báo giá (đã lọc chống spam) sang chat."""
    if not alerts:
        return False
    signal = build_price_alert_signal(alerts)
    return push_gold_signal(signal["type"], signal["title"], signal["body"])


def build_forecast_signal(
    *,
    current_price: float,
    direction: str,
    probability: float,
    expected_close: float,
    lower_close: float | None = None,
    upper_close: float | None = None,
    return_is_baseline: bool = False,
) -> dict:
    """Đóng gói tín hiệu dự báo phiên tới thành tín hiệu 'forecast'.

    Nội dung bám sát tin Telegram thủ công trong app.py (kèm
    lưu ý baseline No change khi mô hình hồi quy không thắng
    baseline) để người đọc trong chat không bị hiểu nhầm.
    """
    lines = [
        "TÍN HIỆU DỰ BÁO GIÁ VÀNG AI",
        f"Giá hiện tại: ${current_price:,.2f} USD/Oz",
        f"Dự báo phiên tới: {direction}",
        f"Độ tin cậy của mô hình: {probability:.1f}%",
        f"Giá đóng cửa ước tính: ${expected_close:,.2f} USD/Oz",
    ]
    if return_is_baseline:
        lines.append(
            "Lưu ý: giá ước tính theo baseline No change (lợi suất 0%), "
            "không phải dự báo của mô hình hồi quy."
        )
    if lower_close is not None and upper_close is not None:
        lines.append(
            f"Khoảng ước lượng: ${lower_close:,.2f} - ${upper_close:,.2f} USD/Oz"
        )
    lines.append("Xác suất phân lớp chưa hiệu chuẩn; khoảng giá không đảm bảo.")
    lines.append("Chỉ mang tính tham khảo, không phải khuyến nghị đầu tư.")
    return {
        "type": "forecast",
        "title": f"Tín hiệu dự báo giá vàng: {direction}",
        "body": "\n".join(lines),
        "room": DEFAULT_ROOM,
        "source": "gold-app",
    }


def push_forecast_signal(**forecast_kwargs) -> bool:
    """Đẩy tín hiệu dự báo (kwargs như build_forecast_signal)."""
    signal = build_forecast_signal(**forecast_kwargs)
    return push_gold_signal(signal["type"], signal["title"], signal["body"])
