import os
import pickle
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Nạp module tin tức Tầng 3
from src.backtest import prepare_walk_forward_backtest_data, run_backtest
from src.data_quality import assess_market_data
from src.forecast_tracking import summarize_forecast_history, update_forecast_history
from src.auto_refresh import (
    DEFAULT_REFRESH_INTERVAL_MINUTES,
    run_refresh_if_due,
)
from src.refresh_pipeline import refresh_market_data as run_market_refresh_pipeline
from src.project_summary import build_project_summary
from src.live_price import fetch_live_gold
from src.market_insights import (
    period_returns,
    price_position,
    rolling_accuracy_series,
    sjc_premium_history,
)
from src.sjc_live import fetch_live_sjc
from src.fx_live import fetch_live_usd_vnd

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:  # The dashboard still works; install requirements for automatic browser refresh.
    st_autorefresh = None
from src.atomic_files import atomic_output_path
from src.sjc_prices import (
    auto_save_live_sjc_quote,
    international_equivalent_vnd_per_luong,
    quote_comparison,
    validate_sjc_quotes,
)
from src.price_alerts import (
    alert_send_key,
    evaluate_price_alerts,
    format_price_alert_message,
    pending_alert_sends,
)
from src.chat_push import (
    build_forecast_signal,
    get_chat_api_url,
    is_chat_push_configured,
    push_gold_signal,
    push_price_alerts,
)
from src.news_sentiment import (
    NewsFetchError,
    NewsTranslationError,
    get_latest_news_sentiment,
    translate_headline_to_vietnamese,
)

st.set_page_config(
    page_title="Gold Market Desk | AI Analytics",
    page_icon="◈",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'gold_data_processed.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'gold_model.pkl')
FORECAST_HISTORY_PATH = os.path.join(BASE_DIR, 'data', 'forecast_history.sqlite3')
SJC_DATA_PATH = os.path.join(BASE_DIR, 'data', 'sjc_prices.csv')

@st.cache_data(ttl=300)
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    return df.sort_values('Date').reset_index(drop=True)

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


@st.cache_data(ttl=900)
def load_news(refresh_key):
    return get_latest_news_sentiment()


@st.cache_data(ttl=86400, max_entries=256, show_spinner=False)
def translate_news_title(title):
    return translate_headline_to_vietnamese(title)


def refresh_market_data():
    return run_market_refresh_pipeline(BASE_DIR)


def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family="Be Vietnam Pro, sans-serif", color="#B9CCDE", size=12),
        margin=dict(l=18, r=18, t=36, b=18),
        hoverlabel=dict(bgcolor="#0D1B2E", bordercolor="rgba(242,193,78,0.55)", font_color="#F4F8FC", font_family="Be Vietnam Pro, sans-serif"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 184, 220, 0.10)", zerolinecolor="rgba(148, 184, 220, 0.18)")
    fig.update_yaxes(gridcolor="rgba(148, 184, 220, 0.10)", zerolinecolor="rgba(148, 184, 220, 0.18)")
    return fig

# Refresh the browser periodically while the dashboard is open. A separate
# worker/OS scheduler can refresh data even when no browser is connected.
if st_autorefresh is not None:
    st_autorefresh(interval=15 * 60 * 1000, key="gold_market_page_refresh")

try:
    AUTO_REFRESH_INTERVAL_MINUTES = max(
        1,
        int(
            os.getenv(
                "GOLD_AUTO_REFRESH_MINUTES",
                str(DEFAULT_REFRESH_INTERVAL_MINUTES),
            )
        ),
    )
except ValueError:
    AUTO_REFRESH_INTERVAL_MINUTES = DEFAULT_REFRESH_INTERVAL_MINUTES
try:
    auto_refresh_status = run_refresh_if_due(
        BASE_DIR,
        refresh_market_data,
        interval_minutes=AUTO_REFRESH_INTERVAL_MINUTES,
    )
    if auto_refresh_status.get("changed"):
        st.cache_data.clear()
except (OSError, RuntimeError, TimeoutError, ValueError) as auto_refresh_error:
    auto_refresh_status = {
        "status": "error",
        "message": str(auto_refresh_error),
    }

df = load_data()
model_payload = load_model()

if df is None or df.empty:
    st.error("Chưa tìm thấy dữ liệu đã xử lý. Hãy tải dữ liệu thị trường để tạo bộ dữ liệu dashboard.")
    if st.button("Tải và chuẩn bị dữ liệu thị trường"):
        with st.spinner("Đang tải dữ liệu, tính chỉ báo và kiểm định lại mô hình..."):
            refresh_market_data()
        st.cache_data.clear()
        st.rerun()
    st.stop()
    
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

/* ===== Hệ thiết kế 11/12/2026: navy sâu + điểm nhấn vàng, thẻ kính mờ.
   Font CHỈ scope vào phần tử chữ — tuyệt đối không dùng selector
   phổ quát (dấu sao) vì sẽ phá font icon Material của Streamlit. */
h1, h2, h3, h4, h5, h6, p, label, li, td, th, input, textarea, select, button,
[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    font-family: 'Be Vietnam Pro', 'Segoe UI', system-ui, sans-serif;
}

.stApp {
    background:
        radial-gradient(1100px 520px at 85% -10%, rgba(242, 193, 78, 0.10), transparent 60%),
        radial-gradient(900px 600px at -10% 0%, rgba(38, 92, 158, 0.22), transparent 55%),
        linear-gradient(180deg, #081426 0%, #060D18 45%, #050B14 100%);
    color: #EDF3FA;
}
[data-testid="stHeader"] {
    background: rgba(6, 13, 24, 0.72);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
}
.block-container {
    max-width: 1460px;
    padding-top: 2.6rem;
    padding-bottom: 4rem;
}
h1, h2, h3 { color: #F4F8FC; letter-spacing: -0.02em; font-weight: 700; }
h2 { font-size: 1.35rem !important; margin-top: 1.7rem !important; }
h3 { font-size: 1.08rem !important; }
[data-testid="stCaptionContainer"] { color: #93A9BF; }
[data-testid="stMarkdownContainer"] p { line-height: 1.68; color: #D7E3EF; }
hr { border-color: rgba(148, 184, 220, 0.14) !important; }

/* ===== Sidebar kính mờ ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10, 22, 40, 0.96), rgba(7, 16, 30, 0.98));
    border-right: 1px solid rgba(148, 184, 220, 0.16);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #F4F8FC; }
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label { color: #A9BFD4; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #7E96AE; }

/* ===== Thẻ metric kính mờ ===== */
[data-testid="stMetric"] {
    background: linear-gradient(150deg, rgba(23, 42, 68, 0.72), rgba(11, 24, 42, 0.72));
    border: 1px solid rgba(148, 184, 220, 0.18);
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    transition: border-color 180ms ease, transform 180ms ease, box-shadow 180ms ease;
}
[data-testid="stMetric"]:hover {
    border-color: rgba(242, 193, 78, 0.45);
    transform: translateY(-2px);
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.42), 0 0 0 1px rgba(242, 193, 78, 0.08);
}
[data-testid="stMetricLabel"] {
    color: #9FB3C8;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
[data-testid="stMetricValue"] {
    color: #FFFFFF;
    font-size: clamp(1.2rem, 1.65vw, 1.62rem);
    font-weight: 800;
    letter-spacing: -0.02em;
}
[data-testid="stMetricDelta"] { font-size: 0.8rem; font-weight: 600; }
[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: normal; }

/* ===== Tabs dạng viên thuốc ===== */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.4rem;
    padding: 0.4rem;
    border: 1px solid rgba(148, 184, 220, 0.16);
    border-radius: 16px;
    background: rgba(10, 22, 40, 0.66);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}
[data-testid="stTabs"] [data-testid="stTab"] {
    color: #A9BFD4;
    font-weight: 600;
    padding: 0.62rem 1.15rem;
    border-radius: 11px;
    border-bottom: none !important;
    transition: background 160ms ease, color 160ms ease;
}
[data-testid="stTabs"] [data-testid="stTab"]:hover {
    color: #FFFFFF;
    background: rgba(148, 184, 220, 0.10);
}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
    color: #1A1405 !important;
    background: linear-gradient(135deg, #FFD97A, #F2C14E 55%, #D9A62E) !important;
    box-shadow: 0 8px 22px rgba(242, 193, 78, 0.28);
}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p {
    color: #1A1405 !important;
    font-weight: 700;
}

/* ===== Nút bấm ===== */
.stButton > button,
[data-testid="stDownloadButton"] > button,
[data-testid="stFileUploader"] button {
    border-radius: 12px;
    border: 1px solid rgba(148, 184, 220, 0.28);
    background: linear-gradient(150deg, rgba(28, 50, 80, 0.9), rgba(14, 29, 50, 0.9));
    color: #EDF3FA;
    font-weight: 600;
    padding: 0.55rem 1.1rem;
    transition: border-color 160ms ease, transform 160ms ease, box-shadow 160ms ease;
}
.stButton > button:hover:not(:disabled),
[data-testid="stDownloadButton"] > button:hover,
[data-testid="stFileUploader"] button:hover {
    border-color: rgba(242, 193, 78, 0.7);
    color: #FFE9B0;
    transform: translateY(-1px);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.36);
}
.stButton > button:disabled { opacity: 0.45; }

/* ===== Ô nhập / chọn / trượt ===== */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stTextInput"] > div > div {
    background: rgba(10, 22, 40, 0.78);
    border: 1px solid rgba(148, 184, 220, 0.24);
    border-radius: 12px;
    color: #EDF3FA;
}
[data-testid="stSelectbox"] > div > div:focus-within,
[data-testid="stNumberInput"] > div > div:focus-within,
[data-testid="stTextInput"] > div > div:focus-within {
    border-color: rgba(242, 193, 78, 0.75);
    box-shadow: 0 0 0 3px rgba(242, 193, 78, 0.14);
}
[data-testid="stSlider"] [role="slider"] {
    background: #F2C14E;
    border: 2px solid #FFE9B0;
    box-shadow: 0 4px 14px rgba(242, 193, 78, 0.45);
}
[data-testid="stCheckbox"] label,
[data-testid="stRadio"] label { font-weight: 500; }

/* ===== Cảnh báo / expander / bảng / biểu đồ ===== */
[data-testid="stAlert"] {
    border-radius: 16px;
    border: 1px solid rgba(148, 184, 220, 0.22);
    background: rgba(13, 27, 46, 0.78);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}
[data-testid="stExpander"] {
    border: 1px solid rgba(148, 184, 220, 0.18);
    border-radius: 16px;
    background: rgba(10, 22, 40, 0.55);
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 184, 220, 0.18);
    border-radius: 16px;
    overflow: hidden;
}
div[data-testid="stPlotlyChart"] {
    border: 1px solid rgba(148, 184, 220, 0.18);
    border-radius: 18px;
    background: linear-gradient(160deg, rgba(16, 32, 54, 0.66), rgba(8, 18, 33, 0.66));
    padding: 0.55rem;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.30);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}
[data-testid="stFileUploader"] section {
    border: 1px dashed rgba(242, 193, 78, 0.4);
    border-radius: 16px;
    background: rgba(10, 22, 40, 0.5);
}

/* ===== Thanh cuộn ===== */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: rgba(8, 18, 33, 0.6); }
::-webkit-scrollbar-thumb {
    background: rgba(120, 155, 190, 0.35);
    border-radius: 8px;
    border: 2px solid rgba(8, 18, 33, 0.6);
}
::-webkit-scrollbar-thumb:hover { background: rgba(242, 193, 78, 0.55); }

/* ===== Hero đầu trang ===== */
.market-header {
    position: relative;
    display: flex; justify-content: space-between; align-items: center; gap: 1.2rem;
    padding: 1.7rem 1.8rem; margin: .4rem 0 1.6rem;
    background:
        radial-gradient(560px 220px at 92% 0%, rgba(242, 193, 78, 0.16), transparent 62%),
        linear-gradient(115deg, rgba(20, 40, 68, 0.88) 0%, rgba(10, 22, 40, 0.88) 62%, rgba(24, 34, 30, 0.88) 100%);
    border: 1px solid rgba(148, 184, 220, 0.24);
    border-radius: 22px;
    box-shadow: 0 22px 48px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    overflow: hidden;
}
.market-header::before {
    position: absolute;
    inset: 0 auto 0 0;
    width: 4px;
    background: linear-gradient(180deg, #FFD97A, #F2C14E 55%, #B58A2C);
    content: "";
}
.market-brand { display: flex; align-items: center; gap: 1.1rem; min-width: 0; flex: 1 1 auto; }
.market-brand > div:last-child { min-width: 0; }
.market-logo {
    display: grid; place-items: center; width: 54px; height: 54px;
    flex: 0 0 54px;
    border: 1px solid rgba(242, 193, 78, 0.5);
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(242, 193, 78, 0.28), rgba(242, 193, 78, 0.08));
    color: #FFD97A; font-weight: 800; font-size: 1.15rem;
    box-shadow: 0 10px 26px rgba(242, 193, 78, 0.20);
}
.market-kicker {
    color: #F2C14E; text-transform: uppercase; letter-spacing: .16em;
    font-size: .7rem; font-weight: 700; line-height: 1.6;
    white-space: nowrap;
}
.market-title {
    color: #FFFFFF; font-weight: 800; font-size: 1.55rem;
    letter-spacing: -0.02em; margin-top: .14rem; white-space: nowrap;
}
.market-subtitle { color: #A9BFD4; font-size: .82rem; margin-top: .24rem; }
.market-meta { color: #B9CCDE; text-align: right; font-size: .78rem; line-height: 1.85; flex: 0 1 auto; }
.market-meta strong { color: #FFFFFF; }
.market-live { color: #3ED598; font-weight: 700; letter-spacing: .06em; }
.market-stale { color: #F2C14E; font-weight: 700; letter-spacing: .06em; }
.section-kicker {
    color: #F2C14E; text-transform: uppercase; letter-spacing: .16em;
    font-size: .7rem; font-weight: 700; margin: 1.4rem 0 .35rem;
}

/* ===== Nút về cộng đồng Chat (sidebar) =====
   Font chỉ scope vào chính phần tử link này, không dùng
   selector phổ quát để tránh phá font icon Material. */
.chat-home-link {
    display: block;
    margin-top: 0.55rem;
    padding: 0.58rem 1rem;
    border: 1px solid rgba(242, 193, 78, 0.75);
    border-radius: 12px;
    background: linear-gradient(135deg, #FFD97A, #F2C14E 55%, #D9A62E);
    box-shadow: 0 8px 22px rgba(242, 193, 78, 0.22);
    color: #1A1405 !important;
    font-family: 'Be Vietnam Pro', 'Segoe UI', system-ui, sans-serif;
    font-weight: 700;
    font-size: 0.92rem;
    text-align: center;
    text-decoration: none !important;
    transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
}
.chat-home-link:hover {
    color: #1A1405 !important;
    text-decoration: none !important;
    transform: translateY(-1px);
    filter: brightness(1.05);
    box-shadow: 0 12px 28px rgba(242, 193, 78, 0.32);
}

@media (max-width: 760px) {
    .market-header { align-items: flex-start; flex-direction: column; padding: 1.3rem; }
    .market-meta { text-align: left; }
    .market-title { white-space: normal; }
    [data-testid="stMetric"] { padding: 14px 15px; }
}
</style>
""")

latest_row = df.iloc[-1]
data_health = assess_market_data(df)
data_status_label = {
    'ready': 'DATA READY',
    'stale': 'DỮ LIỆU CHẬM',
    'error': 'DỮ LIỆU CÓ LỖI',
}[data_health['status']]
data_status_class = 'market-live' if data_health['status'] == 'ready' else 'market-stale'
# Số ngày lịch thực tế từ phiên mới nhất đến hôm nay. Header phải hiện
# cả con số này: chỉ hiện "trễ N ngày làm việc" sẽ cho ra "trễ 0" vào
# cuối tuần (ví dụ phiên Thứ Sáu, xem vào Chủ Nhật) và trông như dữ
# liệu trùng thời gian thực trong khi đã cách 2 ngày lịch.
calendar_age_days = data_health.get('calendar_age_days') or 0
st.html(f"""
<div class="market-header">
  <div class="market-brand">
    <div class="market-logo">Au</div>
    <div>
      <div class="market-kicker">Gold market intelligence</div>
      <div class="market-title">Gold Market Desk</div>
      <div class="market-subtitle">XAU · AI signal · risk monitoring</div>
    </div>
  </div>
  <div class="market-meta">
    <div><span class="{data_status_class}">● {data_status_label}</span></div>
    <div>Phiên dữ liệu mới nhất &nbsp; <strong>{latest_row['Date']:%d/%m/%Y}</strong></div>
    <div>{data_health['row_count']:,} dòng · trễ {data_health['business_days_lag']} ngày làm việc · cách {calendar_age_days} ngày lịch</div>
  </div>
</div>
""")
if data_health['status'] == 'error':
    st.error(
        "Dữ liệu có vấn đề về cấu trúc hoặc giá trị. Hãy cập nhật/kiểm tra dữ liệu trước khi "
        "dựa vào tín hiệu."
    )
elif data_health['status'] == 'stale':
    st.warning("Dữ liệu đã trễ hơn 5 ngày làm việc. Hãy cập nhật trước khi dùng tín hiệu.")
elif data_health['calendar_age_days'] and data_health['calendar_age_days'] >= 2:
    st.info("Phiên mới nhất cách hôm nay từ 2 ngày lịch trở lên — thường là do thị trường nghỉ cuối tuần/ngày lễ; hãy đối chiếu ngày phiên mới nhất.")

# SIDEBAR
st.sidebar.markdown("### MARKET DESK")
st.sidebar.caption("GOLD · QUANT ANALYTICS")
st.sidebar.divider()
st.sidebar.subheader("Bảng điều khiển")
if st.sidebar.button("↻ Cập nhật dữ liệu thị trường", use_container_width=True):
    try:
        with st.spinner("Đang tải dữ liệu, kiểm tra thay đổi và cập nhật mô hình nếu có dữ liệu mới..."):
            manual_status = run_refresh_if_due(
                BASE_DIR,
                refresh_market_data,
                interval_minutes=AUTO_REFRESH_INTERVAL_MINUTES,
                force=True,
            )
    except (OSError, RuntimeError, TimeoutError, ValueError) as error:
        st.error(f"Không thể cập nhật thị trường: {error}")
    else:
        if manual_status.get("status") == "error":
            st.error(f"Cập nhật thất bại: {manual_status.get('message', 'Lỗi không rõ')}")
        else:
            st.cache_data.clear()
            st.rerun()

st.sidebar.caption(f"Phiên dữ liệu mới nhất: {latest_row['Date']:%d/%m/%Y}")
refresh_schedule = (
    "mỗi ngày"
    if AUTO_REFRESH_INTERVAL_MINUTES == DEFAULT_REFRESH_INTERVAL_MINUTES
    else f"mỗi {AUTO_REFRESH_INTERVAL_MINUTES} phút"
)
st.sidebar.caption(f"Tự cập nhật: {refresh_schedule} khi dashboard mở")
if auto_refresh_status.get("status") == "error":
    st.sidebar.warning(
        "Lần cập nhật tự động gần nhất thất bại: "
        + str(auto_refresh_status.get("message", ""))[:220]
    )
elif auto_refresh_status.get("last_success_utc"):
    st.sidebar.caption(f"Lần kiểm tra tự động thành công gần nhất (UTC): {auto_refresh_status['last_success_utc']}")
with st.sidebar.expander("Chất lượng và độ mới dữ liệu"):
    st.write(f"Trạng thái: **{data_status_label}**")
    st.write(f"Số bản ghi: {data_health['row_count']:,}")
    st.write(f"Trễ: {data_health['business_days_lag']} ngày làm việc")
    st.write(f"Ngày lịch từ phiên gần nhất: {data_health['calendar_age_days']}")
    if data_health['issues']:
        for issue in data_health['issues']:
            st.warning(issue)
    else:
        st.success("Không phát hiện ngày trùng, giá đóng cửa lỗi hoặc ngày tương lai.")
num_days = st.sidebar.slider(
    "Khoảng thời gian biểu đồ (phiên)",
    min_value=1,
    max_value=len(df),
    value=min(180, len(df)),
)

st.sidebar.subheader("Theo dõi rủi ro")
enable_layer1 = st.sidebar.checkbox("Cảnh báo biến động", value=True)
enable_layer2 = st.sidebar.checkbox("Điều chỉnh vị thế theo biến động", value=True)
enable_layer3 = st.sidebar.checkbox("Phân tích tin tức", value=True)

st.sidebar.subheader("Cảnh báo Telegram")
telegram_direction_filter = st.sidebar.selectbox(
    "Cho phép gửi hướng",
    ['Tất cả', 'Chỉ tín hiệu tăng', 'Chỉ tín hiệu giảm'],
    key='telegram_direction_filter_v2',
)
telegram_min_confidence = st.sidebar.slider(
    "Điểm xác suất tối thiểu để gửi (%)",
    min_value=50,
    max_value=95,
    value=60,
    step=5,
    key='telegram_min_confidence',
)
st.sidebar.caption("Chỉ gửi khi bạn chủ động bấm nút; ứng dụng không tự gửi tin.")

st.sidebar.subheader("Cảnh báo giá theo ngưỡng")
st.sidebar.caption(
    "Đặt ngưỡng 0 nghĩa là tắt ngưỡng đó. Cảnh báo hiện nổi bật ở "
    "Tab 1 (GC=F) và Tab 4 (SJC) ngay khi giá vượt ngưỡng."
)
alert_gold_upper = st.sidebar.number_input(
    "GC=F vượt lên trên (USD/oz)", min_value=0.0, value=0.0, step=10.0,
    key='alert_gold_upper',
)
alert_gold_lower = st.sidebar.number_input(
    "GC=F giảm xuống dưới (USD/oz)", min_value=0.0, value=0.0, step=10.0,
    key='alert_gold_lower',
)
alert_sjc_upper = st.sidebar.number_input(
    "SJC bán ra vượt lên trên (₫/lượng)", min_value=0.0, value=0.0,
    step=500_000.0, format="%.0f", key='alert_sjc_upper',
)
alert_sjc_lower = st.sidebar.number_input(
    "SJC bán ra giảm xuống dưới (₫/lượng)", min_value=0.0, value=0.0,
    step=500_000.0, format="%.0f", key='alert_sjc_lower',
)
alert_telegram_enabled = st.sidebar.checkbox(
    "Gửi cảnh báo giá qua Telegram khi vượt ngưỡng",
    value=False,
    key='alert_telegram_enabled',
    help=(
        "Mặc định tắt. Chỉ khi bạn bật ô này, ứng dụng mới gửi "
        "Telegram lúc giá vừa vượt ngưỡng — tối đa 1 lần mỗi "
        "ngưỡng mỗi ngày, không gửi lặp khi trang tự làm mới."
    ),
)

st.sidebar.subheader("Đẩy tín hiệu sang app Chat (MVP tích hợp)")
chat_push_enabled = st.sidebar.checkbox(
    "Đẩy tín hiệu sang app Chat",
    value=False,
    key='chat_push_enabled',
    help=(
        "Mặc định tắt. Chỉ khi bạn bật ô này, cảnh báo giá vượt "
        "ngưỡng mới được đẩy sang phòng 'gold-signals' của app "
        "Chat Realtime (tin của Bot Giá Vàng) — cùng cơ chế "
        "chống spam 1 lần mỗi ngưỡng mỗi ngày như Telegram. "
        "Nút đẩy tín hiệu dự báo thủ công nằm ở Tab 1, cạnh "
        "nút gửi Telegram."
    ),
)
if not is_chat_push_configured():
    st.sidebar.caption(
        "Chưa đặt GOLD_BOT_SECRET: hãy đặt biến môi trường "
        "GOLD_BOT_SECRET trùng với BOT_SECRET phía app Chat "
        "(và CHAT_API_URL nếu app Chat không chạy ở "
        "http://127.0.0.1:8000) thì mới đẩy được sang Chat."
    )
else:
    st.sidebar.caption(f"App Chat đích: {get_chat_api_url()} · phòng gold-signals.")

# Đường về nhà chung: app Chat là nơi chính, dashboard vàng chỉ là
# một phần nhúng phía sau. Mở tab mới (target="_blank") để thoát
# khỏi iframe khi đang xem trong app Chat, không mất phiên dashboard.
st.sidebar.html(
    '<a class="chat-home-link" href="http://127.0.0.1:8000" '
    'target="_blank" rel="noopener noreferrer">💬 Về cộng đồng Chat</a>'
)


def _active_price_alerts(gold_price=None, sjc_sell=None):
    return evaluate_price_alerts(
        gold_price=gold_price,
        gold_upper=alert_gold_upper or None,
        gold_lower=alert_gold_lower or None,
        sjc_sell=sjc_sell,
        sjc_upper=alert_sjc_upper or None,
        sjc_lower=alert_sjc_lower or None,
    )


def _maybe_send_price_alerts(alerts):
    """Gửi Telegram cho cảnh báo giá — chỉ khi user đã bật opt-in.

    Chống spam: khóa trong session theo (ngưỡng, ngày); mỗi
    ngưỡng chỉ gửi 1 lần/ngày cho tới khi giá quay lại phía
    an toàn (app mở khóa lại ở nơi gọi khi cảnh báo hết).
    """
    if not alerts or not alert_telegram_enabled:
        return
    today = pd.Timestamp.now().date()
    sent_keys = st.session_state.setdefault('price_alert_sent_keys', set())
    pending = pending_alert_sends(alerts, sent_keys, today)
    if not pending:
        return
    from src.telegram_bot import send_telegram_message

    try:
        send_telegram_message(format_price_alert_message(pending))
    except (RuntimeError, OSError, ValueError) as error:
        st.warning(f"Không gửi được cảnh báo giá qua Telegram: {error}")
    else:
        for alert in pending:
            sent_keys.add(alert_send_key(alert, today))
        st.success("Đã gửi cảnh báo giá qua Telegram.")


def _maybe_push_price_alerts(alerts):
    """Đẩy cảnh báo giá sang app Chat — chỉ khi user đã bật opt-in.

    Cùng cơ chế chống spam với Telegram nhưng dùng bộ khóa
    riêng trong session (price_alert_chat_sent_keys): mỗi
    ngưỡng chỉ đẩy 1 lần/ngày cho tới khi giá quay lại phía
    an toàn. Chưa đặt GOLD_BOT_SECRET thì bỏ qua lặng lẽ —
    sidebar đã hiện caption hướng dẫn, không báo lỗi lặp.
    """
    if not alerts or not chat_push_enabled:
        return
    if not is_chat_push_configured():
        return
    today = pd.Timestamp.now().date()
    sent_keys = st.session_state.setdefault('price_alert_chat_sent_keys', set())
    pending = pending_alert_sends(alerts, sent_keys, today)
    if not pending:
        return
    if push_price_alerts(pending):
        for alert in pending:
            sent_keys.add(alert_send_key(alert, today))
        st.success("Đã đẩy cảnh báo giá sang app Chat (phòng gold-signals).")
    else:
        st.warning(
            "Không đẩy được cảnh báo giá sang app Chat: kiểm tra "
            "app Chat đang chạy và GOLD_BOT_SECRET khớp BOT_SECRET."
        )


def _release_inactive_alert_keys(active_alerts, key_prefixes=None):
    """Mở khóa gửi lại cho ngưỡng hiện không còn bị vượt.

    key_prefixes giới hạn nhóm ngưỡng được xét (ví dụ chỉ nhóm
    "gold_" trong fragment giá trực tiếp) để không vô tình mở
    khóa của nhóm ngưỡng khác đang còn bị vượt.
    """
    today = pd.Timestamp.now().date()
    suffix = f":{today.isoformat()}"
    active_keys = {alert_send_key(a, today) for a in active_alerts}
    # Áp dụng cho cả khóa Telegram lẫn khóa đẩy sang Chat.
    for state_key in ('price_alert_sent_keys', 'price_alert_chat_sent_keys'):
        sent_keys = st.session_state.get(state_key)
        if not sent_keys:
            continue
        kept = set()
        for key in sent_keys:
            if not key.endswith(suffix):
                kept.add(key)
            elif key_prefixes and not any(
                key.startswith(f"{prefix}:") for prefix in key_prefixes
            ):
                kept.add(key)
            elif key in active_keys:
                kept.add(key)
        st.session_state[state_key] = kept


st.sidebar.subheader("Chỉ báo trên biểu đồ")
show_sma = st.sidebar.checkbox("Đường trung bình SMA", value=True)
show_bb = st.sidebar.checkbox("Dải Bollinger", value=True)
show_daily_vol = st.sidebar.checkbox("Lợi suất hàng ngày", value=True)
chart_type = st.sidebar.radio(
    "Kiểu biểu đồ giá",
    ["Đường", "Nến"],
    index=0,
    key='price_chart_type',
    help="Nến dùng dữ liệu Open/High/Low/Close có sẵn; thiếu cột OHLC thì tự lùi về biểu đồ đường.",
)

df_view = df.tail(num_days).copy()
forecast_history = pd.DataFrame()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Thị trường & tín hiệu",
    "Hiệu suất chiến lược",
    "Chất lượng mô hình",
    "Giá vàng SJC",
    "Tổng quan đồ án",
])

@st.cache_data(ttl=30, show_spinner=False)
def _cached_live_gold():
    return fetch_live_gold()


def _render_live_gold():
    """Dải giá vàng trực tiếp ở đầu Tab 1.

    Chỉ phần này tự chạy lại mỗi 60 giây nhờ st.fragment,
    toàn bộ trang không phải tải lại. Lấy giá tối đa mỗi
    30 giây qua cache; lấy không được thì báo nhẹ một dòng
    và phần còn lại của tab vẫn hiển thị giá phiên gần nhất.
    """
    live = _cached_live_gold()
    if live is None:
        st.caption(
            "Giá trực tiếp: tạm thời không lấy được — "
            "đang hiển thị giá phiên gần nhất ở dưới."
        )
        return

    live_col, chart_col = st.columns([1, 2])
    live_col.metric(
        "Vàng trực tiếp · USD/oz",
        f"${live['price']:,.2f}",
        f"{live['change']:+.2f} ({live['change_pct']:+.2f}%)"
        " so với đóng cửa trước",
    )
    gold_alerts = _active_price_alerts(gold_price=float(live['price']))
    for alert in gold_alerts:
        st.error(
            f"⚠ CẢNH BÁO GIÁ: {alert['label']} "
            f"{alert['threshold']:,.0f} {alert['unit']} — "
            f"hiện tại {alert['price']:,.2f} {alert['unit']}."
        )
    if gold_alerts:
        _maybe_send_price_alerts(gold_alerts)
        _maybe_push_price_alerts(gold_alerts)
    else:
        _release_inactive_alert_keys([], key_prefixes=("gold_above", "gold_below"))
    if live["quote_time"] is not None:
        live_col.caption(
            f"Cập nhật: {live['quote_time']:%H:%M:%S %d/%m/%Y}"
            f" (giờ VN) · {live['source']} · Nguồn Yahoo có"
            " thể trễ khoảng 10 phút so với sàn."
        )

    series = live.get("series")
    if series is not None and len(series) > 1:
        fig_live = px.line(series, x="Time", y="Close")
        fig_live.update_layout(
            height=140,
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis_title=None,
            yaxis_title=None,
        )
        chart_col.plotly_chart(fig_live, use_container_width=True)


live_gold_strip = (
    st.fragment(run_every=60)(_render_live_gold)
    if hasattr(st, "fragment")
    else _render_live_gold
)

# ================= TAB 1 =================
with tab1:
    st.caption("MARKET SNAPSHOT")
    live_gold_strip()
    col1, col2 = st.columns(2)

    prev_close = df.iloc[-2]['Close'] if len(df) > 1 else latest_row['Close']
    diff = latest_row['Close'] - prev_close
    pct = (diff / prev_close) * 100 if prev_close else 0.0

    col1.metric("Vàng · USD/oz", f"${latest_row['Close']:,.2f}", f"{diff:+.2f} ({pct:+.2f}%)")

    if 'USD_Index' in latest_row:
        dxy_ret = latest_row.get('USD_Index_Return', 0.0)*100
        col2.metric("USD Index", f"{latest_row['USD_Index']:.2f}", f"{dxy_ret:+.2f}%")

    col3, col4 = st.columns(2)
    if 'US10Y_Yield' in latest_row:
        _yield = latest_row['US10Y_Yield']
        col3.metric(
            "Lợi suất 10Y",
            f"{_yield:.2f}%" if pd.notna(_yield) else "Chưa có dữ liệu",
        )

    daily_range = latest_row.get('Daily_Range_USD', 0.0)
    col4.metric("Biên độ phiên", f"${daily_range:.2f}", f"{latest_row.get('Daily_Range_Pct', 0.0):.2f}%")

    # Nâng cấp 11/12/2026 — vị thế giá & hiệu suất theo kỳ, tính
    # trực tiếp từ lịch sử đóng cửa thật đang có trong df.
    position = price_position(df, window=252)
    returns_by_period = period_returns(df)
    if position is not None:
        st.html('<div class="section-kicker">Vị thế giá · 252 phiên gần nhất</div>')
        pos1, pos2, pos3, pos4 = st.columns(4)
        pos1.metric(
            "Đỉnh 252 phiên",
            f"${position['window_high']:,.2f}",
            f"{position['distance_from_high_pct']:+.2f}% so với đỉnh"
            f" · {position['window_high_date']:%d/%m/%Y}",
            delta_color="off",
        )
        pos2.metric(
            "Đáy 252 phiên",
            f"${position['window_low']:,.2f}",
            f"{position['distance_from_low_pct']:+.2f}% so với đáy"
            f" · {position['window_low_date']:%d/%m/%Y}",
            delta_color="off",
        )
        pos3.metric(
            "Phân vị trong lịch sử",
            f"{position['percentile_full']:.1f}%",
            f"cao hơn {position['percentile_full']:.1f}% trong"
            f" {position['history_sessions']:,} phiên đã có",
            delta_color="off",
        )
        pos4.metric(
            "Phiên kể từ đỉnh",
            f"{position['sessions_since_high']}",
            "0 nghĩa là phiên mới nhất đang ở đỉnh 252 phiên",
            delta_color="off",
        )
    if returns_by_period:
        st.html('<div class="section-kicker">Hiệu suất giá đóng cửa theo kỳ</div>')
        period_columns = st.columns(len(returns_by_period))
        for column, item in zip(period_columns, returns_by_period):
            column.metric(
                item["label"],
                f"{item['return_pct']:+.2f}%",
                f"từ {item['from_date']:%d/%m/%Y}",
                delta_color="off",
            )
        st.caption(
            "Hiệu suất và vị thế giá chỉ mô tả quá khứ từ dữ liệu đóng cửa "
            "đang có trong ứng dụng; không dự báo tương lai và không phải "
            "khuyến nghị đầu tư."
        )

    # Phiên mới nhất vừa tự cập nhật có thể thiếu một số chỉ báo
    # (ví dụ lợi suất 10Y chưa có cho phiên đang hình thành, hoặc
    # nguồn của một cột lỗi khiến cả cột trống). Điền bằng giá trị
    # thật gần nhất trước đó (ffill), cột nào chưa từng có giá trị
    # thì dùng trung vị lịch sử của chính cột đó. Nếu vẫn còn cột
    # trống hoàn toàn thì ẩn tín hiệu kèm lý do rõ ràng — tuyệt đối
    # không để predict() ném lỗi NaN làm sập cả tab, và không tự
    # bịa số thay cho chỉ báo chưa từng có dữ liệu.
    signal_input_vector = None
    filled_features = []
    missing_features = []
    if model_payload is not None:
        _feature_cols = model_payload['feature_cols']
        filled_features = [
            col for col in _feature_cols if pd.isna(latest_row.get(col))
        ]
        _candidate = (
            df[_feature_cols]
            .ffill()
            .fillna(df[_feature_cols].median(numeric_only=True))
            .iloc[[-1]]
        )
        missing_features = [
            col for col in _feature_cols
            if pd.isna(_candidate.iloc[0][col])
        ]
        if not missing_features:
            signal_input_vector = _candidate

    if (
        model_payload is not None
        and data_health['status'] != 'error'
        and signal_input_vector is not None
    ):
        model = model_payload['model']
        feature_cols = model_payload['feature_cols']
        input_vector = signal_input_vector

        pred = model.predict(input_vector)[0]
        confidence = float(model.predict_proba(input_vector)[0][pred])
        proba = confidence * 100
        return_model = model_payload.get('return_model')
        # Khi không mô hình hồi quy nào thắng baseline "No change" trên
        # validation, train.py lưu return_model=None. Khi đó lợi suất dự
        # báo 0% là của baseline, KHÔNG phải dự báo của mô hình hồi quy,
        # và giao diện phải nói rõ điều này thay vì trình bày như một
        # ước tính thật (xem khối hiển thị bên dưới).
        return_is_baseline = return_model is None
        predicted_return_pct = (
            float(return_model.predict(input_vector)[0])
            if return_model is not None else 0.0
        )
        interval_half_width_pct = float(
            model_payload.get('prediction_interval_pct', 0.0)
        )
        expected_close = latest_row['Close'] * (1 + predicted_return_pct / 100)
        lower_close = latest_row['Close'] * (
            1 + (predicted_return_pct - interval_half_width_pct) / 100
        )
        upper_close = latest_row['Close'] * (
            1 + (predicted_return_pct + interval_half_width_pct) / 100
        )
        forecast_history = update_forecast_history(
            FORECAST_HISTORY_PATH,
            df[['Date', 'Target', 'Return', 'Close']],
            {
                'date': latest_row['Date'],
                'prediction': int(pred),
                'confidence': confidence,
                'model_name': model_payload['model_name'],
                'previous_direction': int(latest_row['Return'] > 0),
                'predicted_return_pct': predicted_return_pct,
                'reference_close': float(latest_row['Close']),
                'prediction_interval_pct': interval_half_width_pct,
                'model_version': model_payload.get(
                    'trained_at',
                    (
                        f"{model_payload['model_name']}:"
                        f"{model_payload.get('walk_forward', {}).get('test_end_date', 'legacy')}"
                    ),
                ),
            },
        )
        direction = "TĂNG" if pred == 1 else "GIẢM"
        signal_text = (
            f"Tín hiệu mô hình: {direction} · "
            f"xác suất lớp dự báo {proba:.1f}%"
        )
        if pred == 1:
            st.success(signal_text)
        else:
            st.error(signal_text)
        st.caption(
            "Mô hình phân lớp 2 lớp: GIẢM nghĩa là dự báo giá đóng cửa "
            "phiên tới không cao hơn phiên này (giảm hoặc đi ngang; "
            "đi ngang gần như không xảy ra với giá vàng). Tín hiệu chỉ "
            "là thông tin tham khảo, không phải lời khuyên đầu tư."
        )
        if filled_features:
            st.caption(
                "Lưu ý dữ liệu: phiên mới nhất chưa có "
                + ", ".join(filled_features)
                + " nên tín hiệu dùng giá trị thật gần nhất trước đó "
                "của các chỉ báo này; hãy chờ dữ liệu phiên đầy đủ "
                "để tín hiệu chính xác hơn."
            )
        if return_is_baseline:
            st.metric(
                "Giá đóng cửa ước tính phiên tới",
                f"${expected_close:,.2f}",
                "baseline No change · lợi suất 0%",
            )
            st.warning(
                "Mô hình hồi quy lợi suất không thắng được baseline "
                "'No change' trên tập validation, nên hệ thống đang dùng "
                "dự báo lợi suất 0% của baseline: giá ước tính bằng đúng "
                "giá hiện tại, đây KHÔNG phải giá do mô hình hồi quy dự "
                "báo. Chỉ tín hiệu TĂNG / GIẢM ở trên là từ mô "
                "hình phân lớp."
            )
        else:
            st.metric(
                "Giá đóng cửa ước tính phiên tới",
                f"${expected_close:,.2f}",
                f"{predicted_return_pct:+.3f}%",
            )
        interval_level = model_payload.get(
            'return_metrics',
            {},
        ).get('prediction_interval_level', 0.90)
        st.caption(
            f"Khoảng ước lượng {(interval_level * 100):.0f}%: "
            f"${lower_close:,.2f} – ${upper_close:,.2f}. "
            "Độ rộng lấy từ sai số validation; không phải mức giá đảm bảo."
        )
        st.caption(
            "Xác suất tăng/giảm là điểm predict_proba chưa hiệu chuẩn; "
            "không nên hiểu là xác suất chính xác ngoài thực tế."
        )
        direction_allowed = (
            telegram_direction_filter == 'Tất cả'
            or (telegram_direction_filter == 'Chỉ tín hiệu tăng' and pred == 1)
            or (telegram_direction_filter == 'Chỉ tín hiệu giảm' and pred == 0)
        )
        confidence_allowed = proba >= telegram_min_confidence
        if not direction_allowed:
            st.caption("Chưa gửi: hướng tín hiệu không khớp bộ lọc Telegram.")
        elif not confidence_allowed:
            st.caption(
                f"Chưa gửi: độ tin cậy {proba:.1f}% thấp hơn ngưỡng "
                f"{telegram_min_confidence}%."
            )
        if st.button(
            "Gửi tín hiệu này qua Telegram",
            key="send_telegram_signal",
            disabled=not (direction_allowed and confidence_allowed),
        ):
            from src.telegram_bot import send_telegram_message

            telegram_text = (
                "TÍN HIỆU DỰ BÁO GIÁ VÀNG AI\n"
                f"Giá hiện tại: ${latest_row['Close']:,.2f} USD/Oz\n"
                f"Dự báo phiên tới: {direction}\n"
                f"Độ tin cậy của mô hình: {proba:.1f}%\n"
                f"Giá đóng cửa ước tính: ${expected_close:,.2f} USD/Oz\n"
                + (
                    "Lưu ý: giá ước tính theo baseline No change "
                    "(lợi suất 0%), không phải dự báo của mô hình hồi quy.\n"
                    if return_is_baseline else ""
                )
                + f"Khoảng ước lượng: ${lower_close:,.2f} - ${upper_close:,.2f} USD/Oz\n"
                "Xác suất phân lớp chưa hiệu chuẩn; khoảng giá không đảm bảo.\n"
                "Chỉ mang tính tham khảo, không phải khuyến nghị đầu tư."
            )
            try:
                send_telegram_message(telegram_text)
            except (RuntimeError, OSError, ValueError) as error:
                st.error(str(error))
            else:
                st.success("Đã gửi tín hiệu Telegram.")
        if not chat_push_enabled:
            st.caption(
                "Đẩy sang app Chat: bật ô 'Đẩy tín hiệu sang app Chat' "
                "ở thanh bên để dùng nút dưới đây."
            )
        elif not is_chat_push_configured():
            st.caption(
                "Đẩy sang app Chat: chưa đặt GOLD_BOT_SECRET "
                "(xem hướng dẫn ở thanh bên) nên nút dưới đây chưa đẩy được."
            )
        if st.button(
            "Đẩy tín hiệu dự báo sang Chat",
            key="push_forecast_to_chat",
            disabled=not chat_push_enabled,
        ):
            forecast_signal = build_forecast_signal(
                current_price=float(latest_row['Close']),
                direction=direction,
                probability=proba,
                expected_close=expected_close,
                lower_close=lower_close,
                upper_close=upper_close,
                return_is_baseline=return_is_baseline,
            )
            if push_gold_signal(
                forecast_signal["type"],
                forecast_signal["title"],
                forecast_signal["body"],
            ):
                st.success("Đã đẩy tín hiệu dự báo sang app Chat (phòng gold-signals).")
            else:
                st.error(
                    "Không đẩy được sang app Chat: kiểm tra app Chat "
                    "đang chạy, CHAT_API_URL đúng và GOLD_BOT_SECRET "
                    "khớp BOT_SECRET phía Chat."
                )
    elif model_payload is not None and missing_features:
        st.error(
            "Đã tạm ẩn tín hiệu vì dữ liệu hiện tại thiếu hoàn toàn "
            "các chỉ báo: " + ", ".join(missing_features)
            + ". Hãy cập nhật lại dữ liệu thị trường; ứng dụng không "
            "tự bịa số thay cho chỉ báo chưa có dữ liệu."
        )
    elif model_payload is not None:
        st.error("Đã tạm ẩn tín hiệu vì dữ liệu có lỗi kiểm tra. Hãy cập nhật dữ liệu rồi thử lại.")
    else:
        st.warning("Chưa có mô hình đã huấn luyện.")

    st.divider()

    if enable_layer1:
        current_vol = latest_row.get('Volatility_20_Ann', 0.0)
        vol_spike = latest_row.get('Volatility_Spike_Flag', 0)

        if vol_spike == 1 or current_vol > 20.0:
            st.error("**RỦI RO BIẾN ĐỘNG CAO**\n\n"
                     f"Biến động thường niên: `{current_vol:.1f}%`. "
                     "Cân nhắc giảm quy mô vị thế và đánh giá lại rủi ro trước khi giao dịch.")
        else:
            st.success("**BIẾN ĐỘNG TRONG NGƯỠNG THEO DÕI**\n\n"
                       f"Biến động thường niên hiện tại: `{current_vol:.1f}%`. Đây là chỉ báo tham khảo, không phải khuyến nghị đầu tư.")

    if enable_layer3:
        st.subheader("Tin tức & rủi ro địa chính trị")
        if st.button("Làm mới tin tức", key="refresh_news"):
            st.session_state['news_refresh_key'] = st.session_state.get('news_refresh_key', 0) + 1
        refresh_key = st.session_state.get('news_refresh_key', 0)
        try:
            news_data = load_news(refresh_key)
        except NewsFetchError as error:
            st.error(str(error))
        else:
            n_col1, n_col2 = st.columns([1, 2])
            with n_col1:
                st.metric("Điểm cảm xúc tiêu đề", f"{news_data['avg_sentiment']:.2f}",
                          "Có từ khóa rủi ro" if news_data['crisis_flag'] else "Không phát hiện từ khóa rủi ro")
                if news_data['crisis_flag']:
                    st.warning(f"Có tiêu đề chứa từ khóa rủi ro ({news_data['crisis_count']}).")
                else:
                    st.info("Không phát hiện từ khóa rủi ro trong tiêu đề.")

            with n_col2:
                st.markdown("**Tin thật mới nhất · Google News RSS**")
                translation_available = True
                for item in news_data['news_list']:
                    icon = "🔴" if item['is_crisis'] else "·"
                    article_url = item.get('url', '')
                    original_title = item.get('title', '')
                    translated_title = original_title
                    if translation_available:
                        try:
                            translated_title = translate_news_title(original_title)
                        except NewsTranslationError:
                            translation_available = False
                    if article_url:
                        st.markdown(f"{icon} **{item['source']}** · [{translated_title}]({article_url})")
                    else:
                        st.write(f"{icon} **{item['source']}** · {translated_title}")
                    if translated_title != original_title:
                        st.caption(f"Nguyên văn: {original_title} · {item['published_at']}")
                    else:
                        st.caption(item['published_at'])
                if not translation_available:
                    st.warning("Không thể dịch một số tiêu đề; các tin đó đang hiển thị bằng ngôn ngữ gốc.")
            st.caption("Tin và liên kết bài gốc lấy từ Google News RSS; tiêu đề được dịch sang tiếng Việt, kèm nguyên văn để đối chiếu. Bản dịch máy có thể chưa chính xác tuyệt đối. Bản dịch được lưu tối đa 24 giờ; tin RSS tối đa 15 phút. Điểm cảm xúc chỉ dựa trên từ khóa tiêu đề gốc.")

    st.subheader("Giá vàng và chỉ báo kỹ thuật")
    fig = go.Figure()
    ohlc_cols = {'Open', 'High', 'Low', 'Close'}
    use_candlestick = (
        chart_type == "Nến" and ohlc_cols.issubset(df_view.columns)
    )
    if chart_type == "Nến" and not use_candlestick:
        st.caption(
            "Dữ liệu đang xem thiếu cột Open/High/Low/Close nên "
            "chưa vẽ được biểu đồ nến — đang hiển thị biểu đồ đường."
        )
    if use_candlestick:
        fig.add_trace(go.Candlestick(
            x=df_view['Date'],
            open=df_view['Open'], high=df_view['High'],
            low=df_view['Low'], close=df_view['Close'],
            name='Nến OHLC',
            increasing_line_color='#54C99A',
            decreasing_line_color='#F07178',
        ))
    else:
        fig.add_trace(go.Scatter(x=df_view['Date'], y=df_view['Close'], mode='lines', name='Giá đóng cửa', line=dict(color='#F2C14E', width=2.4)))

    if show_sma:
        for col_name, color in [('SMA_7', '#3B82F6'), ('SMA_14', '#8B5CF6'), ('SMA_50', '#EF4444'), ('SMA_200', '#10B981')]:
            if col_name in df_view.columns:
                fig.add_trace(go.Scatter(x=df_view['Date'], y=df_view[col_name], mode='lines', name=col_name, line=dict(color=color, width=1)))

    if show_bb and 'BB_Upper' in df_view.columns and 'BB_Lower' in df_view.columns:
        fig.add_trace(go.Scatter(x=df_view['Date'], y=df_view['BB_Upper'], mode='lines', name='BB Upper', line=dict(color='#9CA3AF', dash='dash')))
        fig.add_trace(go.Scatter(x=df_view['Date'], y=df_view['BB_Lower'], mode='lines', name='BB Lower', line=dict(color='#9CA3AF', dash='dash')))

    fig.update_layout(xaxis_title="Ngày giao dịch", yaxis_title="USD / oz", hovermode="x unified", height=440, xaxis_rangeslider_visible=False)
    style_chart(fig)
    st.plotly_chart(fig, width="stretch")

    if show_daily_vol and 'Daily_Return_Pct' in df_view.columns:
        st.subheader("Lợi suất theo phiên")
        colors = ['#54C99A' if val >= 0 else '#F07178' for val in df_view['Daily_Return_Pct']]
        fig_d = go.Figure()
        fig_d.add_trace(go.Bar(x=df_view['Date'], y=df_view['Daily_Return_Pct'], marker_color=colors, name="Lợi suất (%)"))
        fig_d.update_layout(xaxis_title="Ngày", yaxis_title="Lợi suất (%)", height=300, hovermode="x unified")
        style_chart(fig_d)
        st.plotly_chart(fig_d, width="stretch")
    st.download_button(
        "Tải CSV dữ liệu đang xem",
        data=df_view.to_csv(index=False).encode('utf-8-sig'),
        file_name="gold_market_data.csv",
        mime="text/csv",
    )

@st.cache_data(ttl=60, show_spinner=False)
def _cached_live_sjc():
    return fetch_live_sjc()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_live_fx():
    return fetch_live_usd_vnd()


def _render_live_sjc():
    """Khối giá SJC trực tiếp ở đầu Tab 4.

    Tự chạy lại mỗi 60 giây nhờ st.fragment như dải giá
    trực tiếp ở Tab 1; lấy giá tối đa mỗi 60 giây qua
    cache. Không lấy được thì báo nhẹ một dòng, phần
    lịch sử CSV bên dưới vẫn hiển thị bình thường.
    """
    st.subheader("Giá SJC trực tiếp")
    live = _cached_live_sjc()
    if live is None:
        st.caption(
            "Giá trực tiếp: tạm thời không lấy được từ nguồn"
            " trực tuyến — hãy xem báo giá gần nhất trong"
            " phần lịch sử bên dưới."
        )
        return

    buy_col, sell_col, spread_col = st.columns(3)
    buy_col.metric(
        "SJC mua vào (trực tiếp)", f"{live['buy']:,.0f} ₫/lượng"
    )
    sell_col.metric(
        "SJC bán ra (trực tiếp)", f"{live['sell']:,.0f} ₫/lượng"
    )
    spread_col.metric(
        "Chênh lệch mua–bán", f"{live['spread']:,.0f} ₫"
    )

    if live["quote_time"] is not None:
        time_text = (
            f"Báo giá lúc {live['quote_time']:%H:%M %d/%m/%Y}"
        )
    else:
        time_text = (
            f"Lấy lúc {live['fetched_at']:%H:%M:%S %d/%m/%Y}"
        )
    st.caption(
        f"{time_text} (giờ VN) · Nguồn: {live['source']} · "
        "Tự làm mới mỗi 60 giây. Giá SJC là giá niêm yết của"
        " doanh nghiệp, chỉ đổi khi doanh nghiệp cập nhật"
        " bảng giá."
    )


live_sjc_strip = (
    st.fragment(run_every=60)(_render_live_sjc)
    if hasattr(st, "fragment")
    else _render_live_sjc
)


# ================= TAB 4: VIETNAM SJC QUOTES =================
with tab4:
    st.subheader("Giá vàng miếng SJC Việt Nam")
    live_sjc_strip()
    st.caption(
        "Khối trực tiếp phía trên tự động lấy giá từ bảng giá PNJ (dự phòng: vang.today). "
        "Phần lịch sử phía dưới dùng tệp CSV do bạn cung cấp. Hãy xác minh nguồn và thời điểm cập nhật."
    )
    st.markdown(
        "Tệp CSV cần các cột `Date`, `Buy_VND_per_luong`, `Sell_VND_per_luong`, `Source`. "
        "Ngày dùng định dạng YYYY-MM-DD; giá tính bằng VND/lượng."
    )
    template_csv = "Date,Buy_VND_per_luong,Sell_VND_per_luong,Source\n"
    st.download_button(
        "Tải mẫu CSV giá SJC", data=template_csv.encode("utf-8-sig"),
        file_name="sjc_prices_template.csv", mime="text/csv", key="download_sjc_template",
    )
    sjc_upload = st.file_uploader("Chọn CSV báo giá SJC", type=["csv"], key="sjc_csv_upload")
    sjc_frame = None
    if sjc_upload is not None:
        try:
            sjc_frame = validate_sjc_quotes(pd.read_csv(sjc_upload))
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Không thể đọc báo giá SJC: {error}")
    elif os.path.exists(SJC_DATA_PATH):
        try:
            sjc_frame = validate_sjc_quotes(pd.read_csv(SJC_DATA_PATH))
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Tệp SJC đã lưu không hợp lệ: {error}")

    if sjc_frame is not None and not sjc_frame.empty:
        if sjc_upload is not None and st.button("Lưu dữ liệu SJC vào ứng dụng", key="save_sjc_quotes"):
            try:
                with atomic_output_path(SJC_DATA_PATH) as temporary_path:
                    sjc_frame.to_csv(temporary_path, index=False, date_format="%Y-%m-%d")
            except OSError as error:
                st.error(f"Không thể lưu dữ liệu SJC: {error}")
            else:
                st.success("Đã lưu báo giá SJC đã kiểm tra vào data/sjc_prices.csv.")
        # Nâng cấp 09/12/2026 — TỰ ĐỘNG LƯU lịch sử SJC: khi báo
        # giá trực tiếp thuộc ngày mới hơn CSV (hoặc giá của ngày
        # hiện tại đã đổi so với dòng đã lưu), tự ghi dòng trực
        # tiếp vào data/sjc_prices.csv, chống trùng theo ngày
        # (dedupe keep="last" trong validate). Nhờ vậy lịch sử
        # không còn phụ thuộc việc bấm tay nút lưu như trước;
        # nút bấm tay bên dưới vẫn giữ làm dự phòng. Nếu user
        # đang xem CSV tải lên (upload) thì KHÔNG tự lưu — chỉ
        # tự lưu vào lịch sử chính thức của ứng dụng.
        live_today = _cached_live_sjc()
        sjc_auto_saved = False
        if live_today is not None and sjc_upload is None:
            try:
                sjc_frame, sjc_auto_saved = auto_save_live_sjc_quote(
                    sjc_frame, live_today, SJC_DATA_PATH
                )
            except OSError as error:
                st.caption(
                    f"Chưa tự lưu được báo giá trực tiếp hôm nay: {error}"
                )
            if sjc_auto_saved:
                st.caption(
                    "Đã tự động lưu báo giá trực tiếp hôm nay vào "
                    "lịch sử data/sjc_prices.csv."
                )
        # Phần hiển thị dùng sjc_frame đã cập nhật ở trên; nếu tự
        # lưu không chạy (đang xem upload, hoặc ghi file lỗi) mà
        # CSV vẫn cũ hơn hôm nay, vẫn gắn tạm dòng trực tiếp cho
        # phần hiển thị như trước để số liệu không kẹt ở ngày cũ.
        sjc_display = sjc_frame
        if live_today is not None:
            live_date = live_today["fetched_at"].date()
            csv_latest_date = pd.Timestamp(sjc_frame.iloc[-1]["Date"]).date()
            if live_date > csv_latest_date:
                live_row = pd.DataFrame([{
                    "Date": pd.Timestamp(live_date),
                    "Buy_VND_per_luong": float(live_today["buy"]),
                    "Sell_VND_per_luong": float(live_today["sell"]),
                    "Source": f"Trực tiếp · {live_today['source']}",
                }])
                sjc_display = (
                    pd.concat([sjc_frame, live_row], ignore_index=True)
                    .sort_values("Date")
                    .reset_index(drop=True)
                )
        latest_sjc = sjc_display.iloc[-1]
        quote_date = pd.Timestamp(latest_sjc["Date"]).date()
        age_days = max((pd.Timestamp.now().date() - quote_date).days, 0)
        if age_days > 3:
            st.warning(f"Báo giá mới nhất đã {age_days} ngày tuổi; hãy kiểm tra lại nguồn trước khi sử dụng.")
        else:
            st.info(f"Ngày báo giá mới nhất: {quote_date:%d/%m/%Y} · Nguồn: {latest_sjc['Source']}")

        sjc_buy, sjc_sell, sjc_spread = st.columns(3)
        sjc_buy.metric("SJC mua vào", f"{latest_sjc['Buy_VND_per_luong']:,.0f} ₫/lượng")
        sjc_sell.metric("SJC bán ra", f"{latest_sjc['Sell_VND_per_luong']:,.0f} ₫/lượng")
        sjc_spread.metric(
            "Chênh lệch mua–bán",
            f"{latest_sjc['Sell_VND_per_luong'] - latest_sjc['Buy_VND_per_luong']:,.0f} ₫",
        )
        sjc_alerts = _active_price_alerts(
            sjc_sell=float(latest_sjc['Sell_VND_per_luong'])
        )
        for alert in sjc_alerts:
            st.error(
                f"⚠ CẢNH BÁO GIÁ: {alert['label']} "
                f"{alert['threshold']:,.0f} {alert['unit']} — "
                f"hiện tại {alert['price']:,.0f} {alert['unit']}."
            )
        if sjc_alerts:
            _maybe_send_price_alerts(sjc_alerts)
            _maybe_push_price_alerts(sjc_alerts)
        else:
            _release_inactive_alert_keys(
                [], key_prefixes=("sjc_above", "sjc_below")
            )
        sjc_chart = go.Figure()
        sjc_chart.add_trace(go.Scatter(
            x=sjc_display["Date"], y=sjc_display["Buy_VND_per_luong"],
            mode="lines+markers", name="Mua vào",
        ))
        sjc_chart.add_trace(go.Scatter(
            x=sjc_display["Date"], y=sjc_display["Sell_VND_per_luong"],
            mode="lines+markers", name="Bán ra",
        ))
        sjc_chart.update_layout(title="Lịch sử báo giá SJC", xaxis_title="Ngày", yaxis_title="VND/lượng", height=390)
        style_chart(sjc_chart)
        st.plotly_chart(sjc_chart, width="stretch", key="sjc_history_chart")

        st.dataframe(sjc_display.sort_values("Date", ascending=False), hide_index=True, width="stretch")
        st.download_button(
            "Tải dữ liệu SJC đã kiểm tra", data=sjc_display.to_csv(index=False).encode("utf-8-sig"),
            file_name="sjc_prices_validated.csv", mime="text/csv", key="download_sjc_validated",
        )
        if len(sjc_display) > len(sjc_frame):
            st.caption(
                "Dòng trực tiếp hôm nay chưa được tự lưu (thường vì "
                "bạn đang xem CSV tải lên, hoặc ghi file lỗi) nên hiện "
                "chỉ gắn vào phần hiển thị. Bấm nút dưới đây để lưu hẳn "
                "lịch sử đang xem vào data/sjc_prices.csv — lần sau mở "
                "app, dòng này vẫn còn trong lịch sử."
            )
            if st.button("Lưu lịch sử kèm báo giá trực tiếp hôm nay", key="save_sjc_with_live"):
                try:
                    with atomic_output_path(SJC_DATA_PATH) as temporary_path:
                        sjc_display.to_csv(temporary_path, index=False, date_format="%Y-%m-%d")
                except OSError as error:
                    st.error(f"Không thể lưu dữ liệu SJC: {error}")
                else:
                    st.success("Đã lưu lịch sử SJC kèm báo giá trực tiếp hôm nay vào data/sjc_prices.csv.")
                    st.rerun()
    else:
        # Chưa có CSV lịch sử: vẫn tự tạo dòng lịch sử đầu tiên từ
        # báo giá trực tiếp hôm nay (giá thật từ nguồn trực tiếp,
        # không phải giá mẫu tự tạo) để các lần mở sau có lịch sử.
        live_first = _cached_live_sjc()
        if live_first is not None and sjc_upload is None:
            try:
                _, first_saved = auto_save_live_sjc_quote(
                    None, live_first, SJC_DATA_PATH
                )
            except OSError:
                first_saved = False
            if first_saved:
                st.success(
                    "Đã tự động tạo lịch sử SJC từ báo giá trực tiếp hôm nay."
                )
                st.rerun()
        st.info(
            "Chưa có dữ liệu SJC. Tải mẫu CSV, điền báo giá có nguồn rõ ràng rồi tải lên. "
            "Các giá trị mẫu không được tự tạo để tránh hiển thị giá sai."
        )

    def _render_live_comparison():
        """Khối so sánh trực tiếp ở cuối Tab 4.

        Tự chạy lại mỗi 60 giây nhờ st.fragment: tỷ giá
        USD/VND, giá vàng thế giới và giá SJC đều lấy trực
        tiếp; thiếu nguồn nào thì báo rõ, và mục nhập tỷ
        giá tay bên dưới vẫn dùng được như trước.
        """
        st.markdown("**So sánh tham khảo với vàng thế giới (trực tiếp)**")
        fx_live = _cached_live_fx()
        if fx_live is None:
            st.caption(
                "Tỷ giá trực tiếp: tạm thời không lấy được — "
                "bạn có thể nhập tỷ giá tay ở mục bên dưới."
            )
            return

        gold_live = _cached_live_gold()
        if gold_live is not None:
            gold_price = float(gold_live["price"])
            gold_label = "Vàng thế giới · USD/oz (trực tiếp)"
        else:
            gold_price = float(latest_row["Close"])
            gold_label = "Vàng thế giới · USD/oz (phiên gần nhất)"

        sjc_live = _cached_live_sjc()
        if sjc_live is not None:
            sjc_mid = (sjc_live["buy"] + sjc_live["sell"]) / 2
            sjc_note = f"SJC trực tiếp · {sjc_live['source']}"
        elif sjc_frame is not None and not sjc_frame.empty:
            last_sjc = sjc_frame.iloc[-1]
            sjc_mid = (
                float(last_sjc["Buy_VND_per_luong"])
                + float(last_sjc["Sell_VND_per_luong"])
            ) / 2
            sjc_note = (
                "SJC theo CSV ngày "
                f"{pd.Timestamp(last_sjc['Date']):%d/%m/%Y}"
            )
        else:
            st.caption(
                "Chưa có giá SJC (trực tiếp hoặc CSV) để so sánh."
            )
            return

        equivalent = international_equivalent_vnd_per_luong(
            gold_price, fx_live["rate"]
        )
        premium = sjc_mid - equivalent
        premium_pct = (sjc_mid / equivalent - 1) * 100

        fx_col, gold_col, eq_col = st.columns(3)
        fx_col.metric(
            "Tỷ giá USD/VND (trực tiếp)", f"{fx_live['rate']:,.0f} ₫"
        )
        gold_col.metric(gold_label, f"${gold_price:,.2f}")
        eq_col.metric(
            "Giá quốc tế quy đổi*", f"{equivalent:,.0f} ₫/lượng"
        )
        prem_col, pct_col = st.columns(2)
        prem_col.metric(
            "Chênh lệch so với giá SJC giữa mua–bán",
            f"{premium:+,.0f} ₫",
        )
        pct_col.metric("Chênh lệch tương đối", f"{premium_pct:+.2f}%")

        if fx_live["quote_time"] is not None:
            fx_time = f"{fx_live['quote_time']:%H:%M %d/%m/%Y}"
        else:
            fx_time = f"{fx_live['fetched_at']:%H:%M %d/%m/%Y}"
        st.caption(
            f"Tỷ giá: {fx_live['source']} · {fx_time} (giờ VN) · "
            f"{sjc_note} · Tự làm mới mỗi 60 giây. *Quy đổi lý "
            "thuyết từ GC=F (USD/ounce troy) và tỷ giá ở trên, "
            "chưa gồm thuế, phí, chi phí nhập khẩu, khác biệt "
            "sản phẩm hay điều kiện thị trường. Không dùng làm "
            "giá giao dịch hoặc khuyến nghị đầu tư."
        )

        # Nâng cấp 11/12/2026 — diễn biến premium SJC theo lịch sử
        # CSV. Tỷ giá giữ cố định ở mức trực tiếp hiện tại (app
        # không lưu lịch sử tỷ giá) nên đường này cho thấy SJC biến
        # động tương đối so với vàng thế giới, không phải premium
        # lịch sử theo tỷ giá từng ngày.
        if sjc_frame is not None and not sjc_frame.empty:
            premium_history = sjc_premium_history(
                sjc_frame, df, float(fx_live["rate"])
            )
            if len(premium_history) >= 2:
                st.html(
                    '<div class="section-kicker">'
                    "Chênh lệch SJC so với giá thế giới quy đổi"
                    " · theo lịch sử báo giá</div>"
                )
                fig_premium = go.Figure()
                fig_premium.add_trace(go.Scatter(
                    x=premium_history["Date"],
                    y=premium_history["premium_pct"],
                    mode="lines+markers",
                    name="Chênh lệch tương đối (%)",
                    line=dict(color="#F2C14E", width=2.4),
                    marker=dict(size=5, color="#FFD97A"),
                    hovertemplate=(
                        "%{x|%d/%m/%Y}<br>Chênh lệch: %{y:+.2f}%"
                        "<extra></extra>"
                    ),
                ))
                fig_premium.add_hline(
                    y=0,
                    line_dash="dash",
                    line_color="rgba(148, 184, 220, 0.45)",
                )
                fig_premium.update_layout(
                    xaxis_title="Ngày báo giá SJC",
                    yaxis_title="Chênh lệch (%)",
                    height=320,
                    hovermode="x unified",
                )
                style_chart(fig_premium)
                st.plotly_chart(
                    fig_premium,
                    width="stretch",
                    key="sjc_premium_history_chart",
                )
                latest_premium = premium_history.iloc[-1]
                st.caption(
                    f"Điểm gần nhất {latest_premium['Date']:%d/%m/%Y}: "
                    f"SJC giữa mua–bán {latest_premium['sjc_mid_vnd']:,.0f} ₫/lượng, "
                    f"chênh {latest_premium['premium_vnd']:+,.0f} ₫ "
                    f"({latest_premium['premium_pct']:+.2f}%) so với giá "
                    "thế giới quy đổi. Toàn bộ đường dùng tỷ giá trực "
                    "tiếp hiện tại giữ cố định và giá đóng cửa thế giới "
                    "của phiên gần nhất không muộn hơn ngày báo giá; "
                    "chưa gồm thuế/phí và không phải giá giao dịch."
                )

    live_comparison_strip = (
        st.fragment(run_every=60)(_render_live_comparison)
        if hasattr(st, "fragment")
        else _render_live_comparison
    )
    live_comparison_strip()

    with st.expander("Hoặc nhập tỷ giá thủ công để so sánh với báo giá CSV"):
        if sjc_frame is not None and not sjc_frame.empty:
            fx = st.number_input(
                "Tỷ giá USD/VND do bạn nhập", min_value=0.0, value=0.0, step=100.0,
                help="Nhập tỷ giá tham chiếu từ nguồn bạn tin cậy. Không tự động cập nhật và không phải báo giá ngân hàng trực tiếp.",
                key="sjc_usd_vnd_rate",
            )
            if fx > 0 and float(latest_row["Close"]) > 0:
                try:
                    comparison = quote_comparison(sjc_frame, float(latest_row["Close"]), fx)
                except ValueError as error:
                    st.error(str(error))
                else:
                    eq_col, premium_col, pct_col = st.columns(3)
                    eq_col.metric("Giá quốc tế quy đổi*", f"{comparison['international_equivalent']:,.0f} ₫/lượng")
                    premium_col.metric("Chênh lệch so với giá SJC giữa mua–bán", f"{comparison['midpoint_premium_vnd']:+,.0f} ₫")
                    pct_col.metric("Chênh lệch tương đối", f"{comparison['midpoint_premium_pct']:+.2f}%")
                    st.caption(
                        "*Quy đổi lý thuyết từ GC=F (USD/ounce troy) và tỷ giá bạn nhập, "
                        "chưa gồm thuế, phí, chi phí nhập khẩu, khác biệt sản phẩm hay điều kiện thị trường. "
                        "Không dùng làm giá giao dịch hoặc khuyến nghị đầu tư."
                    )
            else:
                st.info("Nhập tỷ giá USD/VND để xem phép quy đổi tham khảo; ứng dụng không tự đoán tỷ giá hiện hành.")
        else:
            st.info("Chưa có dữ liệu SJC CSV để so sánh thủ công.")

# ================= TAB 2: BACKTEST QUANT =================
with tab2:
    st.subheader("Hiệu suất mô phỏng")
    st.caption("Backtest dùng duy nhất dự báo ngoài mẫu theo walk-forward; kết quả lịch sử không đảm bảo hiệu suất tương lai.")

    if model_payload is not None and model_payload.get('oos_predictions'):
        try:
            test_data, test_signals = prepare_walk_forward_backtest_data(
                df,
                model_payload['oos_predictions'],
            )
        except (KeyError, TypeError, ValueError) as error:
            st.warning(f"Không thể dùng kết quả kiểm định hiện tại: {error}")
        else:
            col_set1, col_set2, col_set3, col_set4, col_set5 = st.columns(5)
            initial_capital = col_set1.number_input("Số vốn ban đầu (USD):", value=10000, step=1000)
            stop_loss_pct = col_set2.slider("Cắt lỗ tự động (Stop-Loss %):", min_value=0.5, max_value=5.0, value=1.5, step=0.1) / 100
            take_profit_pct = col_set3.slider("Chốt lời tự động (Take-Profit %):", min_value=1.0, max_value=10.0, value=3.0, step=0.5) / 100
            transaction_cost_bps = col_set4.number_input("Phí mỗi chiều (bps):", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            slippage_bps = col_set5.number_input("Trượt giá mỗi chiều (bps):", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            st.caption(
                "Phí và trượt giá được nhập theo basis point (1 bps = 0,01%), "
                "áp dụng cho cả chiều vào và chiều thoát lệnh. Tín hiệu được giữ tối đa một phiên."
            )

            test_df = run_backtest(
                test_data=test_data,
                signals=test_signals,
                initial_capital=initial_capital,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
                volatility_position_sizing=enable_layer2,
            )
            trade_returns = test_df.loc[test_df['Signal'] == 1, 'Net_Return']
            win_trades = int((trade_returns > 0).sum())

            ai_final = test_df['AI_Portfolio'].iloc[-1]
            ai_return_pct = ((ai_final - initial_capital) / initial_capital) * 100

            portfolio_series = pd.Series(test_df['AI_Portfolio'])
            rolling_max = portfolio_series.cummax()
            drawdowns = (portfolio_series - rolling_max) / rolling_max
            max_drawdown = drawdowns.min() * 100

            daily_returns = portfolio_series.pct_change().dropna()
            sharpe_ratio = (
                (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
                if len(daily_returns) > 0 and daily_returns.std() != 0 else 0.0
            )

            total_trades = int((test_df['Signal'].iloc[:-1] == 1).sum())
            win_rate = (win_trades / total_trades * 100) if total_trades > 0 else 0.0

            buy_hold_ret = (test_df['Close'] - test_df['Close'].iloc[0]) / test_df['Close'].iloc[0]
            test_df['Buy_Hold_Portfolio'] = initial_capital * (1 + buy_hold_ret)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tài Sản Cuối Kỳ (AI)", f"${ai_final:,.2f}", f"{ai_return_pct:+.2f}%")
            c2.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}", "Hiệu quả lợi nhuận/rủi ro")
            c3.metric("Max Drawdown (MDD)", f"{max_drawdown:.2f}%", "Mức sụt giảm tối đa")
            c4.metric("Win Rate (%)", f"{win_rate:.1f}%", f"{win_trades}/{total_trades} Lệnh thắng")

            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=test_df['Date'], y=test_df['AI_Portfolio'], name='Chiến Lược Quant AI (Bảo vệ 3 Tầng)', line=dict(color='#10B981', width=2.5)))
            fig_bt.add_trace(go.Scatter(x=test_df['Date'], y=test_df['Buy_Hold_Portfolio'], name='Chiến Lược Buy & Hold', line=dict(color='#6B7280', dash='dash')))
            fig_bt.update_layout(xaxis_title="Ngày", yaxis_title="Vốn mô phỏng (USD)", height=400)
            style_chart(fig_bt)
            st.plotly_chart(fig_bt, width="stretch")
            st.download_button(
                "Tải CSV kết quả backtest",
                data=test_df.to_csv(index=False).encode('utf-8-sig'),
                file_name="gold_backtest_results.csv",
                mime="text/csv",
            )
    elif model_payload is not None:
        st.info("Mô hình hiện tại chưa có kết quả walk-forward. Chạy lại `python src/train.py` để tạo đánh giá ngoài mẫu.")
    else:
        st.info("Huấn luyện mô hình để mở phần mô phỏng hiệu suất.")

# ================= TAB 3: MODEL DIAGNOSTICS =================
with tab3:
    st.subheader("Chất lượng mô hình")
    st.caption("Các chỉ số chính được tính trên dự báo ngoài mẫu theo walk-forward; các mô hình chỉ được chọn bằng validation.")
    if model_payload is not None:
        metrics = model_payload['metrics']
        st.markdown(f"**Mô hình đang sử dụng** · `{model_payload['model_name']}`")
        walk_forward = model_payload.get('walk_forward', {})
        if walk_forward:
            st.info(
                f"Chia theo thời gian: train {walk_forward['train_size']} phiên đến "
                f"{walk_forward['train_end_date']}; validation {walk_forward['validation_size']} phiên đến "
                f"{walk_forward['validation_end_date']}; walk-forward test {walk_forward['test_size']} phiên "
                f"từ {walk_forward['test_start_date']} đến {walk_forward['test_end_date']} "
                f"({walk_forward['fold_count']} đợt, mỗi đợt tối đa {walk_forward['step_size']} phiên)."
            )

        return_metrics = model_payload.get('return_metrics')
        if return_metrics:
            st.markdown("**Đánh giá dự báo mức biến động phiên kế tiếp**")
            return_columns = st.columns(4)
            return_columns[0].metric(
                "MAE walk-forward",
                f"{return_metrics['mae_pct']:.3f}%",
            )
            return_columns[1].metric(
                "RMSE walk-forward",
                f"{return_metrics['rmse_pct']:.3f}%",
            )
            return_columns[2].metric(
                "Đúng hướng dự báo lợi suất",
                f"{return_metrics['directional_accuracy'] * 100:.2f}%",
            )
            return_columns[3].metric(
                "Độ phủ khoảng ước lượng",
                f"{return_metrics['prediction_interval_coverage'] * 100:.1f}%",
                f"mục tiêu {return_metrics['prediction_interval_level'] * 100:.0f}%",
            )
            st.caption(
                f"Mô hình lợi suất được chọn trên validation: "
                f"{model_payload['return_model_name']}. Khoảng ước lượng được xác định "
                "từ phân vị 90% sai số tuyệt đối validation; độ phủ test được báo cáo "
                "riêng, không dùng test để điều chỉnh khoảng."
            )
            return_baseline_metrics = model_payload.get('return_baseline_metrics')
            if return_baseline_metrics:
                return_comparison = pd.DataFrame([
                    {
                        'Đánh giá trên test walk-forward': model_payload['return_model_name'],
                        'MAE': return_metrics['mae_pct'],
                        'RMSE': return_metrics['rmse_pct'],
                        'Đúng hướng': return_metrics['directional_accuracy'],
                    },
                    {
                        'Đánh giá trên test walk-forward': 'Baseline dự báo lợi suất 0%',
                        'MAE': return_baseline_metrics['mae_pct'],
                        'RMSE': return_baseline_metrics['rmse_pct'],
                        'Đúng hướng': return_baseline_metrics['directional_accuracy'],
                    },
                ])
                return_comparison['MAE'] = return_comparison['MAE'].map(
                    lambda value: f"{value:.4f}%"
                )
                return_comparison['RMSE'] = return_comparison['RMSE'].map(
                    lambda value: f"{value:.4f}%"
                )
                return_comparison['Đúng hướng'] = return_comparison['Đúng hướng'].map(
                    lambda value: f"{value * 100:.2f}%"
                )
                st.dataframe(
                    return_comparison,
                    hide_index=True,
                    width="stretch",
                    alt="So sánh dự báo lợi suất với baseline không đổi trên test walk-forward",
                )
            validation_return_metrics = model_payload.get(
                'return_validation_metrics',
                {},
            )
            if validation_return_metrics:
                validation_return_table = pd.DataFrame.from_dict(
                    validation_return_metrics,
                    orient='index',
                ).rename_axis('Ứng viên dự báo lợi suất').reset_index()
                validation_return_table['mae_pct'] = validation_return_table[
                    'mae_pct'
                ].map(lambda value: f"{value:.4f}%")
                validation_return_table['rmse_pct'] = validation_return_table[
                    'rmse_pct'
                ].map(lambda value: f"{value:.4f}%")
                validation_return_table['directional_accuracy'] = validation_return_table[
                    'directional_accuracy'
                ].map(lambda value: f"{value * 100:.2f}%")
                st.dataframe(
                    validation_return_table.rename(columns={
                        'mae_pct': 'MAE',
                        'rmse_pct': 'RMSE',
                        'directional_accuracy': 'Đúng hướng',
                    }),
                    hide_index=True,
                    width="stretch",
                    alt="So sánh mô hình dự báo lợi suất trên tập validation",
                )

        st.subheader("Theo dõi dự báo thực tế")
        st.caption(
            "Dự báo được lưu cục bộ theo ngày và phiên bản mô hình; kết quả chỉ được chấm "
            "khi dữ liệu giá của phiên kế tiếp đã có. Xác suất phân lớp chưa hiệu chuẩn."
        )
        tracking = summarize_forecast_history(forecast_history)
        tracking_window = st.selectbox(
            "Khoảng thời gian theo dõi",
            ['30 ngày gần nhất', '90 ngày gần nhất', 'Toàn bộ lịch sử'],
            index=2,
            key='forecast_tracking_window',
        )
        if tracking_window != 'Toàn bộ lịch sử' and not forecast_history.empty:
            window_days = 30 if tracking_window.startswith('30') else 90
            history_dates = pd.to_datetime(forecast_history['forecast_date'])
            latest_forecast_date = history_dates.max()
            forecast_history = forecast_history.loc[
                history_dates >= latest_forecast_date - pd.Timedelta(days=window_days - 1)
            ].copy()
            tracking = summarize_forecast_history(forecast_history)
        if tracking['resolved_count']:
            tracking_columns = st.columns(4)
            tracking_columns[0].metric("Dự báo đã chấm", tracking['resolved_count'])
            tracking_columns[1].metric(
                "Độ chính xác thực tế",
                f"{tracking['accuracy'] * 100:.2f}%",
            )
            tracking_columns[2].metric(
                "F1 thực tế",
                f"{tracking['f1_score'] * 100:.2f}%",
            )
            tracking_columns[3].metric(
                "Điểm xác suất trung bình",
                f"{tracking['average_confidence'] * 100:.1f}%",
            )
            tracked_baselines = tracking['baseline_metrics']
            if tracked_baselines:
                st.markdown(
                    "**Đối chiếu F1 trên cùng "
                    f"{tracked_baselines['sample_count']} phiên đã chấm**"
                )
                baseline_columns = st.columns(3)
                baseline_columns[0].metric(
                    "Mô hình · F1",
                    f"{tracked_baselines['model']['f1_score'] * 100:.2f}%",
                )
                baseline_columns[1].metric(
                    "Luôn dự báo tăng · F1",
                    f"{tracked_baselines['always_up']['f1_score'] * 100:.2f}%",
                )
                baseline_columns[2].metric(
                    "Theo hướng phiên trước · F1",
                    f"{tracked_baselines['previous_day_direction']['f1_score'] * 100:.2f}%",
                )
                if (
                    tracked_baselines['model']['f1_score']
                    < tracked_baselines['always_up']['f1_score']
                ):
                    st.warning(
                        "Trên các dự báo đã chấm, F1 của mô hình thấp hơn baseline luôn dự báo tăng."
                    )
            tracked_returns = tracking['return_metrics']
            if tracked_returns:
                st.markdown(
                    f"**Sai số giá/lợi suất dự báo thực tế · "
                    f"{tracked_returns['sample_count']} phiên**"
                )
                return_tracking_columns = st.columns(4)
                return_tracking_columns[0].metric(
                    "MAE lợi suất",
                    f"{tracked_returns['mae_pct']:.3f}%",
                )
                return_tracking_columns[1].metric(
                    "MAE baseline 0%",
                    f"{tracked_returns['zero_baseline_mae_pct']:.3f}%",
                )
                return_tracking_columns[2].metric(
                    "RMSE lợi suất",
                    f"{tracked_returns['rmse_pct']:.3f}%",
                )
                return_tracking_columns[3].metric(
                    "Đúng hướng",
                    f"{tracked_returns['directional_accuracy'] * 100:.1f}%",
                )
                if tracked_returns['mae_pct'] >= tracked_returns['zero_baseline_mae_pct']:
                    st.warning("Lợi suất dự báo chưa tốt hơn baseline 0% trên giai đoạn đã chọn.")
                tracked_returns_history = tracking['resolved_history'].dropna(
                    subset=['predicted_return_pct', 'actual_return_pct']
                )
                if not tracked_returns_history.empty:
                    return_chart_data = tracked_returns_history.melt(
                        id_vars=['forecast_date'],
                        value_vars=['predicted_return_pct', 'actual_return_pct'],
                        var_name='Loại',
                        value_name='Lợi suất (%)',
                    )
                    return_chart_data['Loại'] = return_chart_data['Loại'].map({
                        'predicted_return_pct': 'Dự báo',
                        'actual_return_pct': 'Thực tế',
                    })
                    return_chart = px.line(
                        return_chart_data,
                        x='forecast_date',
                        y='Lợi suất (%)',
                        color='Loại',
                        title='Lợi suất dự báo và thực tế theo phiên',
                    )
                    style_chart(return_chart)
                    st.plotly_chart(
                        return_chart,
                        width='stretch',
                        key='forecast_return_tracking',
                    )
            else:
                st.info(
                    "Chưa có đủ phiên để chấm lợi suất/giá dự báo trong khoảng đã chọn. "
                    "Kết quả sẽ xuất hiện sau khi có giá đóng cửa phiên kế tiếp."
                )
            # Nâng cấp 11/12/2026 — thêm độ chính xác lăn 20 dự báo
            # gần nhất bên cạnh đường lũy kế: lũy kế cho thấy toàn
            # bộ quá trình, đường lăn cho thấy phong độ gần đây có
            # đang tốt lên hay xấu đi so với mốc tung đồng xu 50%.
            accuracy_series = rolling_accuracy_series(
                tracking['resolved_history'], window=20
            )
            accuracy_long = accuracy_series.melt(
                id_vars=['forecast_date'],
                value_vars=[
                    'cumulative_accuracy_pct',
                    'rolling_accuracy_pct',
                ],
                var_name='Chuỗi',
                value_name='Độ chính xác (%)',
            )
            accuracy_long['Chuỗi'] = accuracy_long['Chuỗi'].map({
                'cumulative_accuracy_pct': 'Lũy kế từ đầu',
                'rolling_accuracy_pct': 'Lăn 20 dự báo gần nhất',
            })
            accuracy_chart = px.line(
                accuracy_long,
                x='forecast_date',
                y='Độ chính xác (%)',
                color='Chuỗi',
                title=(
                    'Độ chính xác lũy kế và lăn 20 dự báo '
                    'theo ngày dự báo'
                ),
                color_discrete_map={
                    'Lũy kế từ đầu': '#7FB2E5',
                    'Lăn 20 dự báo gần nhất': '#F2C14E',
                },
            )
            accuracy_chart.add_hline(
                y=50,
                line_dash='dash',
                line_color='rgba(148, 184, 220, 0.5)',
                annotation_text='Mốc 50%',
                annotation_position='bottom right',
            )
            accuracy_chart.update_layout(height=340, yaxis_range=[0, 100])
            style_chart(accuracy_chart)
            if not accuracy_series.empty:
                last_accuracy = accuracy_series.iloc[-1]
                st.caption(
                    f"Gần nhất: lũy kế "
                    f"{last_accuracy['cumulative_accuracy_pct']:.1f}%, "
                    f"lăn {int(last_accuracy['rolling_n'])} dự báo gần "
                    f"nhất {last_accuracy['rolling_accuracy_pct']:.1f}%. "
                    "Mẫu nhỏ nên đường lăn dao động mạnh; đây là kết quả "
                    "đối chiếu quá khứ, không đảm bảo độ chính xác tương lai."
                )
            st.plotly_chart(
                accuracy_chart,
                width="stretch",
                key="forecast_accuracy_history",
            )
        else:
            st.info("Chưa có dự báo nào được đối chiếu với giá thực tế.")
        if tracking['pending_count']:
            st.caption(
                f"{tracking['pending_count']} dự báo đang chờ dữ liệu giá của phiên kế tiếp."
            )
        if tracking['forecast_count']:
            direction_names = {0: 'GIẢM', 1: 'TĂNG'}
            display_history = tracking['latest_history'].sort_values(
                'forecast_date',
                ascending=False,
            ).head(20).copy()
            display_history['Dự báo'] = display_history['predicted_direction'].map(direction_names)
            # Dự báo đang chờ phiên kế chưa có actual_direction (NaN):
            # map() cho NaN thì bảng hiện "None", phải thay bằng nhãn chờ
            # như các cột lợi suất/giá thực tế ở dưới.
            display_history['Thực tế'] = display_history['actual_direction'].map(direction_names).fillna('Chờ phiên kế')
            display_history['Điểm xác suất'] = display_history['confidence'].map(
                lambda value: f"{value * 100:.1f}%"
            )
            for column, label in (
                ('predicted_return_pct', 'Lợi suất dự báo'),
                ('actual_return_pct', 'Lợi suất thực tế'),
            ):
                missing_label = (
                    'Không lưu ở phiên bản cũ'
                    if column.startswith('predicted') else 'Chờ phiên kế'
                )
                if column not in display_history:
                    display_history[label] = missing_label
                else:
                    display_history[label] = display_history[column].map(
                        lambda value: (
                            f"{value:+.3f}%" if pd.notna(value) else missing_label
                        )
                    )
            for column, label in (
                ('predicted_close', 'Giá ước tính'),
                ('actual_close', 'Giá thực tế'),
            ):
                missing_label = (
                    'Không lưu ở phiên bản cũ'
                    if column.startswith('predicted') else 'Chờ phiên kế'
                )
                if column not in display_history:
                    display_history[label] = missing_label
                else:
                    display_history[label] = display_history[column].map(
                        lambda value: (
                            f"${value:,.2f}" if pd.notna(value) else missing_label
                        )
                    )
            display_history['Ngày dự báo'] = pd.to_datetime(
                display_history['forecast_date']
            ).dt.strftime('%d/%m/%Y')
            history_columns = [
                'Ngày dự báo',
                'Dự báo',
                'Thực tế',
                'Điểm xác suất',
                'Lợi suất dự báo',
                'Lợi suất thực tế',
                'Giá ước tính',
                'Giá thực tế',
                'model_name',
            ]
            visible_history = display_history[history_columns].rename(
                columns={'model_name': 'Mô hình'}
            )
            st.dataframe(
                visible_history,
                hide_index=True,
                width="stretch",
                alt="Lịch sử dự báo hướng giá vàng và kết quả thực tế",
            )
            st.download_button(
                "Tải lịch sử dự báo dạng CSV",
                data=visible_history.to_csv(index=False).encode('utf-8-sig'),
                file_name='lich_su_du_bao_vang.csv',
                mime='text/csv',
                width='stretch',
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
        m3.metric("Recall", f"{metrics['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{metrics['f1_score']*100:.2f}%")

        baseline_metrics = model_payload.get('baseline_metrics', {})
        if baseline_metrics:
            st.markdown("**Đối chiếu trên cùng giai đoạn test**")
            baseline_columns = st.columns(3)
            baseline_columns[0].metric("Mô hình · F1", f"{metrics['f1_score'] * 100:.2f}%")
            baseline_columns[1].metric(
                "Luôn dự báo tăng · F1",
                f"{baseline_metrics['always_up']['f1_score'] * 100:.2f}%",
            )
            baseline_columns[2].metric(
                "Theo hướng phiên trước · F1",
                f"{baseline_metrics['previous_day_direction']['f1_score'] * 100:.2f}%",
            )
            if metrics['f1_score'] < baseline_metrics['always_up']['f1_score']:
                st.warning(
                    "F1 của mô hình hiện thấp hơn baseline luôn dự báo tăng. "
                    "Cần cải thiện và kiểm định thêm trước khi xem tín hiệu là có lợi thế."
                )

        st.divider()
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**10 đặc trưng quan trọng nhất**")
            st.caption(
                "Đây là tầm quan trọng tổng thể trong mô hình, không chứng minh nguyên nhân "
                "hay giải thích riêng cho tín hiệu hôm nay."
            )
            importances = model_payload.get('feature_importances', {})
            if importances:
                top_imp = dict(list(importances.items())[:10])
                fig_imp = px.bar(x=list(top_imp.values()), y=list(top_imp.keys()), orientation='h', color=list(top_imp.values()), color_continuous_scale='Viridis')
                fig_imp.update_layout(yaxis=dict(autorange="reversed"), height=380, showlegend=False)
                style_chart(fig_imp)
                st.plotly_chart(fig_imp, width="stretch")
        with col_m2:
            st.markdown("**Ma trận nhầm lẫn**")
            cm = np.array(metrics['confusion_matrix'])
            fig_cm = px.imshow(cm, text_auto=True, x=['Dự báo GIẢM', 'Dự báo TĂNG'], y=['Thực tế GIẢM', 'Thực tế TĂNG'], color_continuous_scale='Blues')
            fig_cm.update_layout(height=380)
            style_chart(fig_cm)
            st.plotly_chart(fig_cm, width="stretch")

    else:
        st.info(
            "Chưa có mô hình. Chạy `python src/train.py` "
            "để huấn luyện và lưu mô hình."
        )

# ================= TAB 5: PROJECT SUMMARY =================
with tab5:
    st.subheader("Tổng quan và phương pháp thực hiện")
    st.caption(
        "Trang tóm tắt được tạo từ cấu hình và kết quả mô hình hiện có, "
        "có thể dùng làm nội dung tham khảo khi thuyết trình."
    )
    project_summary = build_project_summary(
        latest_row["Date"].strftime("%d/%m/%Y"),
        len(df),
        model_payload,
    )
    summary_columns = st.columns(3)
    summary_columns[0].metric(
        "Phiên dữ liệu mới nhất",
        latest_row["Date"].strftime("%d/%m/%Y"),
    )
    summary_columns[1].metric(
        "Số phiên dữ liệu",
        f"{len(df):,}",
    )
    summary_columns[2].metric(
        "Mô hình phân loại",
        model_payload.get("model_name", "Chưa huấn luyện")
        if model_payload
        else "Chưa huấn luyện",
    )
    st.markdown(project_summary)
    st.download_button(
        "Tải tóm tắt kỹ thuật để báo cáo",
        data=project_summary.encode("utf-8-sig"),
        file_name="tom_tat_do_an_du_bao_gia_vang.md",
        mime="text/markdown",
        key="download_project_summary",
    )
