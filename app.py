# -*- coding: utf-8 -*-
"""
Agoda Hotel Recommender System – Nha Trang
Đồ án tốt nghiệp Data Science | Nhóm: An & Phúc | 08/2026

Chạy local:   streamlit run app.py
"""

import os
import re
import hashlib
import textwrap
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# underthesea: dùng để tách từ tiếng Việt có nghĩa (kèm gán nhãn từ loại) cho
# phần "Từ khóa nổi bật" ở trang Insight — thay vì chỉ split() theo khoảng
# trắng như bản cũ (dễ ra từ vô nghĩa / âm tiết lẻ). Bọc try/except vì môi
# trường deploy (Streamlit Cloud) có thể chưa cài đúng phiên bản — khi đó tự
# rơi về cách tách từ cũ (basic_clean_text) để app không bị crash.
try:
    from underthesea import pos_tag as uts_pos_tag
    HAS_UNDERTHESEA = True
except Exception:
    HAS_UNDERTHESEA = False

# =============================================================================
# 0. CẤU HÌNH CHUNG
# =============================================================================
st.set_page_config(
    page_title="Agoda Hotel Recommender – Nha Trang",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "data"
# Ảnh MINH HOẠ (không phải ảnh thật của đúng khách sạn) — tải sẵn 1 LẦN offline
# bằng script fetch_illustration_photos.py (dùng Pexels/Unsplash, miễn phí,
# không cần thẻ tín dụng) và gán ỔN ĐỊNH theo từng khách sạn (luôn ra cùng 1
# ảnh cho cùng 1 khách sạn, không đổi random mỗi lần tải lại trang) — xem
# get_hotel_image(). GENERIC_IMAGE_DIR chứa 2 thư mục con "resort" và "hotel".
GENERIC_IMAGE_DIR = os.path.join(DATA_DIR, "hotel_images_generic")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
SCORE_COLS = ["Total_Score", "Location", "Cleanliness", "Service",
              "Facilities", "Value_for_money", "Comfort_and_room_quality"]
# Dùng cho radar/breakdown chi tiết theo tiêu chí — KHÔNG gồm Total_Score vì đó là
# điểm tổng hợp (đã hiển thị riêng ở phần tổng quan), để cùng hàng với các tiêu chí
# con sẽ gây trùng lặp/khó so sánh.
DETAIL_SCORE_COLS = [c for c in SCORE_COLS if c != "Total_Score"]
SCORE_LABELS = {
    "Total_Score": "Tổng điểm", "Location": "Vị trí", "Cleanliness": "Sạch sẽ",
    "Service": "Dịch vụ", "Facilities": "Tiện nghi",
    "Value_for_money": "Đáng giá tiền", "Comfort_and_room_quality": "Phòng ốc",
}

# Số lượng ứng viên lấy nội bộ trước khi cho người dùng lọc thêm (hạng sao, địa chỉ...)
# rồi mới cắt xuống "Số lượng gợi ý" người dùng chọn — tránh tình trạng lọc xong
# gần như không còn kết quả nào vì đã giới hạn top-N quá sớm.
CANDIDATE_POOL_SIZE = 200

# Ngưỡng coi 1 tiêu chí là "tương đương trung bình hệ thống": làm tròn cả điểm
# khách sạn và trung bình hệ thống về 2 chữ số thập phân, chỉ khi chênh lệch
# sau khi làm tròn ĐÚNG BẰNG 0 mới tính là tương đương (epsilon nhỏ để tránh
# sai số dấu phẩy động, không phải 1 ngưỡng "gần bằng" tuỳ ý).
NEAR_AVG_THRESHOLD = 0.005

# Tên các trang — dùng chung 1 nơi để tránh gõ sai chuỗi ở nhiều chỗ, đồng thời
# dùng làm giá trị cho st.session_state["nav_page"] (điều hướng bằng các nút
# bấm ở Trang chủ, thông qua "nav_page_override" để tránh lỗi Streamlit không
# cho set lại session_state của 1 widget sau khi widget đó đã được khởi tạo).
PAGE_HOME = "🏠 Trang chủ"
PAGE_CBF = "🔎 Gợi ý theo Sở thích của bạn"
PAGE_CF = "🤝 Gợi ý theo Khách hàng tương tự"
PAGE_INSIGHT = "📊 Insight cho chủ khách sạn"
PAGE_SAVED = "❤️ Đã lưu"
NAV_PAGES = [PAGE_HOME, PAGE_CBF, PAGE_CF, PAGE_INSIGHT, PAGE_SAVED]

CUSTOM_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.hotel-card {
    border-radius: 12px; overflow: hidden; margin-bottom: 20px; padding: 16px 20px 16px 18px;
    background-color: var(--hotel-card-bg, rgba(128,128,128,0.03));
    box-shadow: 0 1px 6px rgba(0,0,0,0.06); border: 1px solid rgba(128,128,128,0.14);
    border-left: 5px solid #FF5A5F; box-sizing: border-box;
}
.hotel-card.reference { border-left-color: #1D5D8C; }
.hotel-card-toprow { display:flex; align-items:center; gap:8px; margin-bottom:6px; flex-wrap:wrap; }
.hotel-card h4 { margin: 0; font-size: 1.12rem; font-weight: 700; display:inline; }
.pill-match {
    display:inline-block; padding: 3px 12px; border-radius: 999px; font-size:0.78rem; font-weight:700;
    background-color:#2E8B57; color:white;
}
.pill-current {
    display:inline-block; padding: 3px 12px; border-radius: 999px; font-size:0.72rem; font-weight:600;
    background-color:#1D5D8C; color:white;
}
.badge-ref { display:none; } /* giữ để tương thích ngược, không dùng nữa */
.badge {
    display:inline-block; padding: 2px 10px; border-radius: 999px;
    background-color:#FF5A5F; color:white; font-size:0.78rem; margin-right:6px; margin-bottom: 4px;
}
.badge-outline {
    display:inline-block; padding: 2px 10px; border-radius: 999px;
    border: 1px solid #FF5A5F; color:#FF5A5F; font-size:0.78rem; margin-right:6px; margin-bottom: 4px;
}
.badge-score {
    display:inline-block; padding: 3px 12px; border-radius: 999px; color:white;
    font-size:0.8rem; font-weight:700; margin-right:6px; margin-bottom: 4px;
}
.badge-tag {
    display:inline-block; padding: 3px 11px; border-radius: 999px; color:white;
    background-color:#1B2A4A; font-size:0.74rem; margin-right:5px; margin-bottom: 5px;
}
.sidebar-footer {
    margin-top: 40px; padding-top: 14px; border-top: 1px solid rgba(128,128,128,0.25);
    font-size: 0.76rem; line-height: 1.5; color: #808495;
}
/* Nút trái tim (Lưu) nằm trong cột riêng (col_heart) ngay cạnh card — xem
   render_hotel_card(). Không cần CSS định vị đặc biệt: Streamlit tự căn 2 cột
   thẳng đỉnh với nhau nên tim tự nhiên nằm ngang hàng đầu card. */
.page-banner {
    position: relative; border-radius: 16px; overflow: hidden; margin-bottom: 18px;
    background: linear-gradient(120deg,#a83a4a,#c96b5c 55%,#e0a385); color: white;
    background-size: cover; background-position: center 60%;
}
.page-banner-illustration { position: absolute; inset: 0; width: 100%; height: 100%; }
.page-banner-overlay {
    position: absolute; inset: 0;
    background: linear-gradient(120deg, rgba(25,15,20,0.68) 0%, rgba(70,35,30,0.42) 55%, rgba(90,50,35,0.22) 100%);
}
.page-banner-content { position: relative; padding: 26px 30px 22px 30px; z-index: 2; }
.page-banner h1 { margin-bottom: 6px; font-size: 1.85rem; text-shadow: 0 1px 6px rgba(0,0,0,0.35); }
.page-banner p { font-size: 1.02rem; opacity: 0.95; margin-bottom: 0; text-shadow: 0 1px 4px rgba(0,0,0,0.3); }
.page-footer {
    margin-top: 46px; padding: 16px 4px 6px 4px; border-top: 1px solid rgba(128,128,128,0.2);
    font-size: 0.78rem; color: #808495; text-align: center; line-height: 1.6;
}
.page-footer a { color: #C96B5C; }
.cta-card { min-height: 132px; display: flex; flex-direction: column; justify-content: flex-start; margin-bottom: 6px; }
.cta-card-title { font-size: 1.3rem; font-weight: 700; margin-bottom: 8px; line-height: 1.3; }
.cta-card-desc { opacity: 0.85; font-size: 0.95rem; line-height: 1.45; }
.badge-rank {
    display:inline-block; font-size:1.1rem; font-weight:700; margin-right:2px;
    vertical-align:middle;
}
.crisp-step {
    min-height: 128px; border-radius: 10px; padding: 12px 14px; margin-bottom: 14px;
    background-color: rgba(128,128,128,0.05); border: 1px solid rgba(128,128,128,0.14);
}
.crisp-step-title { font-weight: 700; margin-bottom: 6px; font-size: 0.98rem; }
.crisp-step-desc { font-size: 0.85rem; opacity: 0.85; line-height: 1.45; }

/* Sidebar: nền trắng/xám mặc định của Streamlit nhìn khá "chìm, buồn" trên
   nền chính cũng trắng — thêm 1 lớp phủ màu ấm rất nhạt (cùng tông với banner
   nhưng độ đậm thấp, KHÔNG chói) để tách bạch 2 vùng rõ hơn mà vẫn nhẹ nhàng. */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFF6F1 0%, #FCEBE3 100%);
    border-right: 1px solid rgba(168,58,74,0.12);
}
[data-testid="stSidebar"] h2 { color: #A83A4A; }
/* Mỗi lựa chọn điều hướng có padding + bo góc riêng, đổi màu nhẹ khi hover
   hoặc đang được chọn — thay cho các nút radio mặc định nhìn phẳng/đơn điệu. */
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    padding: 7px 10px; border-radius: 8px; margin-bottom: 2px;
    transition: background-color 0.15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: rgba(168,58,74,0.09);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: rgba(168,58,74,0.14); font-weight: 600;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# 0bis. BANNER (HEADER) & FOOTER DÙNG CHUNG CHO MỌI TRANG
#   Yêu cầu của cô: mỗi trang cần có header/footer, và banner phải là 1 hình
#   minh hoạ thật. Banner đọc file ảnh từ `data/assets/banner.*` (đặt cạnh
#   CSV trong thư mục data/ để cùng 1 chỗ quản lý khi deploy) và nhúng trực
#   tiếp bằng base64 (không cần host ảnh ở nơi khác). Nếu CHƯA có file ảnh
#   (vd. lúc mới clone code, chưa thêm ảnh vào repo), app tự rơi về hình minh
#   hoạ SVG vẽ sẵn (mặt trời + sóng biển) để không bị lỗi/trắng banner.
# =============================================================================
BANNER_MIME = {"webp": "image/webp", "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}
# Dò NHIỀU thư mục khả dĩ (không phân biệt hoa/thường tên file) — lần trước
# chỉ tìm đúng "data/assets/banner.webp" nên nếu người dùng lỡ đặt ảnh ở
# "assets/banner.webp" (cạnh app.py, không nằm trong data/) hoặc thẳng trong
# "data/banner.webp", hoặc đặt tên hoa/thường khác đi (Banner.WEBP...) thì sẽ
# không tìm thấy — đây chính là lý do banner "add rồi mà không đổi".
BANNER_SEARCH_DIRS = [
    os.path.join(DATA_DIR, "assets"),  # data/assets/
    DATA_DIR,                          # data/
    "assets",                          # assets/ (cạnh app.py)
    ".",                               # cùng cấp app.py
]


@st.cache_data(show_spinner=False)
def _load_banner_image_b64():
    import base64
    for d in BANNER_SEARCH_DIRS:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):  # so sánh chữ thường để không phân biệt hoa/thường
            low = fname.lower()
            if not low.startswith("banner."):
                continue
            ext = low.rsplit(".", 1)[-1]
            if ext not in BANNER_MIME:
                continue
            with open(os.path.join(d, fname), "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            return f"data:{BANNER_MIME[ext]};base64,{b64}"
    return None


BANNER_IMAGE_B64 = _load_banner_image_b64()


def _banner_svg_illustration():
    # QUAN TRỌNG: trả về đúng 1 DÒNG, KHÔNG thụt lề — nếu để SVG nhiều dòng có
    # thụt lề (như bản trước), khi nối vào f-string nhiều dòng của
    # render_page_banner(), đoạn HTML sẽ có >=4 khoảng trắng đầu dòng và bị
    # Markdown hiểu nhầm là "code block" (hiển thị ra chữ thô thay vì render),
    # đây chính là lỗi banner hiện ra toàn bộ thẻ HTML dạng text.
    return (
        '<svg class="page-banner-illustration" viewBox="0 0 1000 220" preserveAspectRatio="xMidYMax slice" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="870" cy="55" r="46" fill="#FFFFFF" opacity="0.18"/>'
        '<circle cx="870" cy="55" r="30" fill="#FFE8A3" opacity="0.55"/>'
        '<g opacity="0.16" fill="#FFFFFF">'
        '<rect x="40" y="120" width="26" height="70"/>'
        '<rect x="72" y="95" width="30" height="95"/>'
        '<rect x="108" y="135" width="22" height="55"/>'
        '<rect x="860" y="110" width="24" height="80"/>'
        '<rect x="890" y="90" width="30" height="100"/>'
        '<rect x="926" y="130" width="20" height="60"/>'
        '</g>'
        '<path d="M0,170 C150,140 300,195 500,165 C700,138 850,190 1000,160 L1000,220 L0,220 Z" fill="#FFFFFF" opacity="0.14"/>'
        '<path d="M0,195 C180,175 320,215 520,190 C720,168 860,205 1000,185 L1000,220 L0,220 Z" fill="#FFFFFF" opacity="0.22"/>'
        '</svg>'
    )


def render_page_banner(title: str, subtitle: str = ""):
    """Header/banner ở đầu MỖI trang — dùng chung 1 hàm để đồng nhất hình ảnh
    thương hiệu xuyên suốt toàn bộ app, tránh lặp HTML ở từng trang.
    Build HTML thành 1 CHUỖI 1 DÒNG DUY NHẤT trước khi đưa vào st.markdown —
    tránh lỗi Markdown hiểu nhầm HTML thụt lề thành code block (xem ghi chú ở
    _banner_svg_illustration)."""
    subtitle_html = f"<p>{subtitle}</p>" if subtitle else ""
    if BANNER_IMAGE_B64:
        style = f'style="background-image:url({BANNER_IMAGE_B64})"'
        html = (
            f'<div class="page-banner" {style}><div class="page-banner-overlay"></div>'
            f'<div class="page-banner-content"><h1>{title}</h1>{subtitle_html}</div>'
            f'</div>'
        )
    else:
        html = (
            f'<div class="page-banner">{_banner_svg_illustration()}'
            f'<div class="page-banner-content"><h1>{title}</h1>{subtitle_html}</div>'
            f'</div>'
        )
    st.markdown(html, unsafe_allow_html=True)


def render_clear_filters_button(label: str, exact_keys=(), prefixes=(), suffixes=(), button_key=None):
    """Nút 'Xóa bộ lọc' RIÊNG cho 1 trang — chỉ xóa các session_state key liên
    quan đến trang đó (không đụng tới trang khác), theo yêu cầu tách biệt bộ
    lọc theo từng trang thay vì 1 nút xóa chung cho toàn app."""
    if st.button(label, key=button_key, use_container_width=True):
        for k in list(st.session_state.keys()):
            # Bỏ hậu tố nội bộ "__w" (key riêng của widget, xem persistent_*
            # bên dưới) trước khi so khớp, để xóa được CẢ giá trị "nhớ được"
            # LẪN giá trị nội bộ của widget — chỉ xóa 1 trong 2 sẽ khiến
            # widget hiển thị lại giá trị cũ do nó ưu tiên đọc từ session_state
            # của chính nó trước khi dùng default/index truyền vào.
            base = k[:-3] if k.endswith("__w") else k
            if base in exact_keys or base.startswith(prefixes) or base.endswith(suffixes):
                del st.session_state[k]
        st.rerun()


# -----------------------------------------------------------------------------
# Widget "nhớ" giá trị xuyên suốt session, kể cả khi chuyển qua trang khác rồi
# quay lại.
#   NGUYÊN NHÂN BUG (đã xác nhận qua thực tế test): Streamlit XÓA session_state
#   của 1 widget nếu widget đó KHÔNG được render trong 1 lượt chạy (vd. khi
#   người dùng đang ở trang Insight thì các widget filter của trang CF không
#   hề được vẽ ra -> Streamlit dọn state của chúng). Vì vậy nếu chỉ gắn
#   key=... thẳng vào widget như bản trước, giá trị lọc sẽ mất khi quay lại
#   trang — đúng như hiện tượng bạn gặp.
#   CÁCH SỬA: tách giá trị "nhớ được" (`key`, một entry PLAIN trong
#   session_state — KHÔNG gắn với widget, nên KHÔNG bị Streamlit dọn) ra khỏi
#   key nội bộ của chính widget (`f"{key}__w"`, chỉ Streamlit dùng để quản lý
#   UI). Mỗi lần render: đọc `key` để tính giá trị mặc định hiển thị, sau khi
#   render thì ghi giá trị mới nhất trở lại `key`. Đây chính là kỹ thuật
#   `hotel_selectbox()` (state_key="current_hotel_id") đã dùng đúng từ đầu.
# -----------------------------------------------------------------------------
def persistent_multiselect(label, options, key, max_selections=None):
    default = [v for v in st.session_state.get(key, []) if v in options]
    val = st.multiselect(label, options, default=default, key=f"{key}__w", max_selections=max_selections)
    st.session_state[key] = val
    return val


def persistent_text_input(label, key, placeholder=None):
    default = st.session_state.get(key, "")
    val = st.text_input(label, value=default, key=f"{key}__w", placeholder=placeholder)
    st.session_state[key] = val
    return val


def persistent_number_input(label, key, min_value, max_value, default_value, step=1):
    default = st.session_state.get(key, default_value)
    val = st.number_input(label, min_value=min_value, max_value=max_value, value=default, step=step, key=f"{key}__w")
    st.session_state[key] = val
    return val


def persistent_selectbox(label, options, key, default_index=0):
    default_val = st.session_state.get(key)
    idx = options.index(default_val) if default_val in options else default_index
    val = st.selectbox(label, options, index=idx, key=f"{key}__w")
    st.session_state[key] = val
    return val


def render_page_footer():
    """Footer ở cuối MỖI trang — thông tin nhóm + nguồn dữ liệu + disclaimer,
    gọi 1 lần duy nhất ở cuối script (đúng lúc, vì mỗi lượt chạy chỉ có 1
    trang được render trong khối if/elif chính). Cũng build thành 1 dòng để
    tránh lỗi tương tự banner."""
    html = (
        '<div class="page-footer">'
        '🏨 <b>Agoda Hotel Advisor</b> · Đồ án tốt nghiệp Data Science — Nhóm 4 · 08/2026<br>'
        'Dữ liệu: đánh giá công khai trên Agoda (Nha Trang, Việt Nam) — chỉ phục vụ mục đích học tập, không dùng cho mục đích thương mại.'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# =============================================================================
# 1. TIỆN ÍCH XỬ LÝ VĂN BẢN (bản rút gọn, không phụ thuộc underthesea
#    để đảm bảo triển khai ổn định trên Streamlit Cloud)
# =============================================================================
@st.cache_data(show_spinner=False)
def load_stopwords():
    path = os.path.join(DATA_DIR, "vietnamese-stopwords.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return set(line.strip() for line in f if line.strip())
    return set()


STOPWORDS = load_stopwords()
VN_CHARS = "0-9a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"


def basic_clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(rf"[^{VN_CHARS}\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def parse_review_date_vn(s):
    m = re.search(r"(\d{1,2}) tháng (\d{1,2}) (\d{4})", str(s))
    if m:
        d, mo, y = map(int, m.groups())
        try:
            return pd.Timestamp(year=y, month=mo, day=d)
        except ValueError:
            return pd.NaT
    return pd.NaT


def to_numeric_vn(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


# =============================================================================
# 2. NẠP DỮ LIỆU
# =============================================================================
@st.cache_data(show_spinner="Đang tải dữ liệu khách sạn...")
def load_hotel_info():
    for fname in ["hotel_info_cleaned.csv", "hotel_info_clean.csv", "hotel_info.csv"]:
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            break
    else:
        return None

    for c in SCORE_COLS + ["comments_count"]:
        if c in df.columns:
            df[c] = to_numeric_vn(df[c])
    if "Hotel_Rank_Num" not in df.columns and "Hotel_Rank" in df.columns:
        def parse_rank(x):
            if isinstance(x, str) and "sao" in x:
                try:
                    return float(x.split(" sao")[0].replace(",", "."))
                except ValueError:
                    return np.nan
            return np.nan
        df["Hotel_Rank_Num"] = df["Hotel_Rank"].apply(parse_rank)
    # LUÔN tự làm sạch lại mô tả cho việc TÌM KIẾM (không tái sử dụng cột
    # Hotel_Description_clean có sẵn trong file export, nếu có — vì cột đó có
    # thể đã qua xử lý riêng của notebook (underthesea, teencode, wrong-word...)
    # theo quy ước khác, khiến từ khóa người dùng gõ vào không khớp được nữa,
    # ví dụ từ mượn tiếng Anh như "resort" có thể bị biến đổi/loại bỏ).
    # Dùng tên cột riêng để không đụng vào cột gốc của notebook (nếu người
    # dùng còn cần dùng cột đó cho việc khác).
    df["Hotel_Description_search"] = df.get("Hotel_Description", "").fillna("").apply(basic_clean_text)
    df["Hotel_ID"] = df["Hotel_ID"].astype(str)
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Đang tải dữ liệu đánh giá...")
def load_hotel_comments():
    for fname in ["hotel_comments_cleaned.csv", "hotel_comments_clean.csv", "hotel_comments.csv"]:
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            break
    else:
        return None

    if "Score_num" not in df.columns and "Score" in df.columns:
        df["Score_num"] = to_numeric_vn(df["Score"])
    # LUÔN tính lại is_positive/is_negative từ Score_num — KHÔNG dùng "if not in
    # df.columns" như trước, vì file export từ notebook (hotel_comments_cleaned.
    # csv) có thể đã có sẵn 2 cột này với ngưỡng CŨ (is_negative = Score < 6).
    # Nếu chỉ tính khi cột chưa tồn tại, app sẽ âm thầm dùng cột cũ trong file,
    # khiến việc đổi ngưỡng trong app.py không có tác dụng gì (đây chính là lý
    # do "Từ khóa nhóm điểm thấp nhất" vẫn báo "Chưa đủ dữ liệu" dù đã sửa code).
    df["is_positive"] = df["Score_num"] >= 8
    # LƯU Ý: điểm thấp nhất trong toàn bộ dữ liệu là 6.3/10 (không có review
    # nào < 6) — đây là đặc điểm thật của dữ liệu Agoda (khách viết review
    # dài có xu hướng chấm điểm cao), đã ghi nhận ở notebook mục 4.3. Ngưỡng
    # "< 6" cũ do đó KHÔNG BAO GIỜ khớp -> "Từ khóa tiêu cực" luôn rỗng, đây
    # không phải lỗi code mà do chọn ngưỡng không còn hợp với dữ liệu thật.
    # Đổi sang "< 8": vẫn là các review được đánh giá tốt trên thang điểm
    # tuyệt đối, nhưng là nhóm THẤP NHẤT so với phần còn lại (~9.3% dữ liệu,
    # đủ lớn để trích từ khóa), giúp phân biệt được "khen ít nhiệt tình hơn"
    # so với phần đông review gần như tuyệt đối.
    df["is_negative"] = df["Score_num"] < 8
    if "Review_Date_parsed" in df.columns:
        df["Review_Date_parsed"] = pd.to_datetime(df["Review_Date_parsed"], errors="coerce")
    elif "Review Date" in df.columns:
        df["Review_Date_parsed"] = df["Review Date"].apply(parse_review_date_vn)
    if "Body_clean" not in df.columns and "Body" in df.columns:
        df["Body_clean"] = df["Body"].fillna("").apply(basic_clean_text)
    if "Hotel ID" in df.columns:
        df["Hotel ID"] = df["Hotel ID"].astype(str)
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_cf_artifacts():
    needed = ["cf_user_factors.csv", "cf_item_factors.csv", "hotel_idx_map.csv", "user_idx_map.csv"]
    paths = {n: os.path.join(DATA_DIR, n) for n in needed}
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    uf = pd.read_csv(paths["cf_user_factors.csv"])
    itf = pd.read_csv(paths["cf_item_factors.csv"])
    hotel_idx_map = pd.read_csv(paths["hotel_idx_map.csv"])
    hotel_idx_map["hotel_id_str"] = hotel_idx_map["hotel_id_str"].astype(str)
    user_idx_map = pd.read_csv(paths["user_idx_map.csv"])

    info_path = os.path.join(DATA_DIR, "model_info.csv")
    model_info = pd.read_csv(info_path).iloc[0].to_dict() if os.path.exists(info_path) else {
        "model_name": "Collaborative Filtering", "rmse": None, "global_mean": 0.0,
    }
    return uf, itf, hotel_idx_map, user_idx_map, model_info


hotel_df = load_hotel_info()
comments_df = load_hotel_comments()
cf_artifacts = load_cf_artifacts()


# =============================================================================
# 3. MÔ HÌNH CONTENT-BASED FILTERING (TF-IDF + Cosine Similarity)
# =============================================================================
@st.cache_resource(show_spinner="Đang xây dựng mô hình gợi ý theo nội dung mô tả...")
def build_cbf_model(df: pd.DataFrame):
    corpus = df["Hotel_Description_search"].fillna("")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    sim_matrix = cosine_similarity(tfidf_matrix)
    return vectorizer, tfidf_matrix, sim_matrix


def recommend_by_hotel(df, sim_matrix, hotel_id, candidate_n=CANDIDATE_POOL_SIZE):
    """Trả về TỐI ĐA candidate_n khách sạn tương tự nhất (chưa lọc thêm, chưa cắt
    theo "Số lượng gợi ý" người dùng chọn) để trang gọi hàm có thể áp thêm bộ lọc
    (hạng sao, địa chỉ...) trước khi hiển thị top-N cuối cùng."""
    idx_map = pd.Series(df.index, index=df["Hotel_ID"])
    if hotel_id not in idx_map.index:
        return pd.DataFrame()
    idx = idx_map[hotel_id]
    scores = sorted(enumerate(sim_matrix[idx]), key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:candidate_n]
    result = df.iloc[[s[0] for s in scores]].copy()
    result["_sim_score"] = [round(s[1] * 100, 1) for s in scores]
    return result


def recommend_by_keywords(df, vectorizer, tfidf_matrix, query, candidate_n=CANDIDATE_POOL_SIZE):
    q_clean = basic_clean_text(query)
    if not q_clean:
        return pd.DataFrame()
    q_vec = vectorizer.transform([q_clean])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranked = sims.argsort()[::-1][:candidate_n]
    result = df.iloc[ranked].copy()
    result["_sim_score"] = [round(sims[i] * 100, 1) for i in ranked]
    return result[result["_sim_score"] > 0]


def apply_secondary_filters(df_candidates: pd.DataFrame, key_prefix: str) -> pd.DataFrame:
    """Cho người dùng lọc thêm trên danh sách kết quả gợi ý (hạng sao, khu vực địa
    chỉ) trước khi lấy top-N cuối cùng để hiển thị. Dùng chung cho cả 2 trang gợi ý."""
    if df_candidates.empty:
        return df_candidates
    with st.expander("🔍 Lọc thêm kết quả (tuỳ chọn)", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            ranks = sorted(df_candidates["Hotel_Rank"].dropna().unique().tolist())
            sel_ranks = persistent_multiselect("⭐ Hạng sao", ranks, key=f"{key_prefix}_ranks")
        with c2:
            addr_kw = persistent_text_input(
                "📍 Từ khóa địa chỉ / khu vực", key=f"{key_prefix}_addr",
                placeholder="VD: Trần Phú, Lộc Thọ...",
            )
    filtered = df_candidates.copy()
    if sel_ranks:
        filtered = filtered[filtered["Hotel_Rank"].isin(sel_ranks)]
    if addr_kw.strip():
        filtered = filtered[filtered["Hotel_Address"].str.contains(addr_kw.strip(), case=False, na=False)]
    return filtered


# =============================================================================
# 4. MÔ HÌNH COLLABORATIVE FILTERING (Matrix Factorization – SGD, numpy)
#    Dùng lại ma trận latent factor (P, Q, bias) mà notebook đã huấn luyện sẵn,
#    suy luận dự đoán bằng numpy dot-product. Model ML truyền thống này được
#    chọn theo yêu cầu của giáo viên (dùng kết quả ML truyền thống, không dùng
#    ALS trong bản deploy) — chi tiết so sánh ALS/PySpark với model này đã thực
#    hiện đầy đủ trong notebook (mục 6.6), không lặp lại ở GUI.
# =============================================================================
def recommend_by_cf_uservec(user_vec, user_bias, itf, hotel_idx_map, hotel_df,
                             seen_hotel_ids=None, top_n=CANDIDATE_POOL_SIZE, global_mean=0.0):
    """Suy luận điểm dự đoán cho MỘT vector user (có thể là vector thật của 1
    user_idx có sẵn, hoặc vector tổng hợp/trung bình có trọng số của một nhóm
    "khách hàng tương tự" — dùng cho tính năng đăng nhập giả lập ở trang CF)."""
    item_bias = itf["bias"].values if "bias" in itf.columns else np.zeros(len(itf))
    item_ids = itf["hotel_idx"].values
    item_mat = itf.drop(columns=[c for c in ["hotel_idx", "bias"] if c in itf.columns]).values

    preds = global_mean + user_bias + item_bias + item_mat.dot(user_vec)
    pred_df = pd.DataFrame({"hotel_idx": item_ids, "predicted_rating": preds})
    pred_df = pred_df.merge(hotel_idx_map, on="hotel_idx", how="left")
    if seen_hotel_ids:
        pred_df = pred_df[~pred_df["hotel_id_str"].isin(seen_hotel_ids)]
    pred_df = pred_df.merge(
        hotel_df[["Hotel_ID", "Hotel_Name", "Hotel_Address", "Hotel_Rank", "Total_Score",
                  "comments_count", "Hotel_Description"] + DETAIL_SCORE_COLS],
        left_on="hotel_id_str", right_on="Hotel_ID", how="left",
    )
    pred_df = pred_df.dropna(subset=["Hotel_Name"]).sort_values("predicted_rating", ascending=False)
    pred_df["predicted_rating"] = pred_df["predicted_rating"].clip(0, 10).round(2)
    return pred_df.head(top_n)



# =============================================================================
# 5. HÀM HIỂN THỊ DÙNG CHUNG
# =============================================================================
@st.cache_data(show_spinner=False)
def get_sample_reviews(hotel_id, n_pos=3, n_neg=2):
    """Lấy 1 mẫu đánh giá bằng text thật (ưu tiên vài đánh giá tích cực nhất +
    vài đánh giá tiêu cực nhất) để người dùng đọc nhanh cảm nhận thật, không
    chỉ nhìn con số điểm."""
    if comments_df is None or "Body" not in comments_df.columns:
        return pd.DataFrame()
    sub = comments_df[comments_df["Hotel ID"] == hotel_id].copy()
    sub = sub.dropna(subset=["Body"])
    sub = sub[sub["Body"].astype(str).str.strip() != ""]
    if sub.empty:
        return pd.DataFrame()
    pos = sub.sort_values("Score_num", ascending=False).head(n_pos)
    neg = sub.sort_values("Score_num", ascending=True).head(n_neg)
    return pd.concat([pos, neg]).drop_duplicates(subset=["Body"])


def build_hotel_options(df: pd.DataFrame):
    """Trả về list (label, hotel_id) đã sort theo tên — KHÔNG hiển thị Hotel_ID
    trong label (chỉ dùng nội bộ để tra cứu). Nếu (hiếm khi) có 2 khách sạn
    trùng tên, tự thêm hậu tố số thứ tự ngắn gọn để tránh chọn nhầm, thay vì
    lộ ID kỹ thuật ra giao diện."""
    d = df.sort_values("Hotel_Name")[["Hotel_ID", "Hotel_Name"]].copy()
    dup_counts = d["Hotel_Name"].value_counts()
    seen = {}
    labels = []
    for name in d["Hotel_Name"]:
        if dup_counts.get(name, 1) > 1:
            seen[name] = seen.get(name, 0) + 1
            labels.append(f"{name} (#{seen[name]})")
        else:
            labels.append(name)
    return list(zip(labels, d["Hotel_ID"]))


def hotel_selectbox(label, df, key=None, state_key="current_hotel_id"):
    """Selectbox chọn khách sạn dùng chung cho nhiều trang. Tự nhớ lựa chọn gần
    nhất qua st.session_state để người dùng không phải chọn lại từ đầu khi
    chuyển qua trang khác (vd: từ trang Gợi ý sang trang Insight)."""
    pairs = build_hotel_options(df)
    labels = [p[0] for p in pairs]
    ids = [p[1] for p in pairs]
    default_idx = 0
    cur = st.session_state.get(state_key)
    if cur in ids:
        default_idx = ids.index(cur)
    chosen_label = st.selectbox(label, labels, index=default_idx, key=key)
    hotel_id = ids[labels.index(chosen_label)]
    st.session_state[state_key] = hotel_id
    return hotel_id


@st.cache_data(show_spinner=False)
def _list_generic_images(category: str):
    d = os.path.join(GENERIC_IMAGE_DIR, category)
    if not os.path.isdir(d):
        return []
    return sorted(
        os.path.join(d, f) for f in os.listdir(d)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )


def get_hotel_image(hotel_id: str, hotel_name: str):
    """Chọn 1 ảnh MINH HOẠ cho khách sạn — không phải ảnh thật của đúng khách
    sạn đó (dữ liệu không có ảnh thật, và tự động lấy ảnh thật từ Agoda lúc
    app chạy là không khả thi — xem trao đổi trước). Ảnh được chọn theo 2 quy
    tắc:
    1. Phân loại "resort" hay "khách sạn" dựa theo tên (đơn giản, dựa vào từ
       khoá "resort" trong Hotel_Name) để ảnh ít nhất đúng THỂ LOẠI.
    2. Chọn ỔN ĐỊNH theo hash(Hotel_ID) trong bộ ảnh của thể loại đó — luôn ra
       CÙNG 1 ảnh cho cùng 1 khách sạn mỗi lần tải lại trang, không random
       nhảy lung tung gây rối mắt khi người dùng quay lại xem.
    Trả về None nếu chưa tải bộ ảnh minh hoạ nào (chạy fetch_illustration_photos.py trước)."""
    if not hotel_id or hotel_id == "nan":
        return None
    category = "resort" if "resort" in (hotel_name or "").lower() else "hotel"
    pool = _list_generic_images(category)
    if not pool:
        # Rơi về thể loại còn lại nếu thể loại chính chưa có ảnh nào
        other = "hotel" if category == "resort" else "resort"
        pool = _list_generic_images(other)
    if not pool:
        return None
    idx = int(hashlib.md5(hotel_id.encode("utf-8")).hexdigest(), 16) % len(pool)
    return pool[idx]


@st.cache_data(show_spinner=False)
def _image_to_base64(path: str):
    """Đọc ảnh -> chuỗi data URI base64, để NHÚNG THẲNG vào HTML tự viết thay
    vì dùng st.image (widget riêng của Streamlit tự thêm khung/khoảng cách
    khó khống chế bằng CSS, gây lệch với phần chữ bên cạnh). Nhúng qua HTML
    tự viết thì kích thước/khoảng cách hoàn toàn do CSS của mình quyết định."""
    import base64
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext = path.rsplit(".", 1)[-1].lower()
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    return f"data:{mime};base64,{b64}"


def _score_tier(score):
    """Trả về (nhãn, màu nền) theo thang điểm kiểu Agoda — dùng cho badge điểm
    số màu, giúp người dùng nhận biết ngay mức đánh giá mà không cần đọc số."""
    if score >= 9:
        return "Tuyệt vời", "#1B7A43"
    if score >= 8:
        return "Rất tốt", "#2E8B57"
    if score >= 7:
        return "Tốt", "#4E9F3D"
    if score >= 6:
        return "Khá", "#C9A227"
    return "Trung bình", "#8A8A8A"


# Từ khoá tiện ích thường gặp trong Hotel_Description -> nhãn hiển thị ngắn
# gọn kèm icon. Dò trực tiếp trên mô tả GỐC (còn dấu, chưa qua basic_clean_text)
# để khớp cụm từ tự nhiên như "hồ bơi", "gần biển" thay vì so từng âm tiết rời.
AMENITY_KEYWORDS = [
    ("hồ bơi", "🏊 Hồ bơi"),
    ("bãi biển", "🏖️ Gần biển"),
    ("view biển", "🌊 View biển"),
    ("bữa sáng", "🍳 Bữa sáng"),
    ("spa", "💆 Spa"),
    ("gym", "🏋️ Gym"),
    ("phòng gym", "🏋️ Gym"),
    ("trung tâm thành phố", "📍 Gần trung tâm"),
    ("yên tĩnh", "🤫 Yên tĩnh"),
    ("sang trọng", "✨ Sang trọng"),
    ("hiện đại", "🆕 Hiện đại"),
    ("gia đình", "👨‍👩‍👧 Phù hợp gia đình"),
    ("sân bay", "✈️ Gần sân bay"),
]
# Tiêu chí điểm chi tiết -> nhãn khi điểm đó nổi bật (>= ngưỡng)
SCORE_TAG_THRESHOLD = 8.5
SCORE_TAGS = {
    "Location": "📍 Vị trí tốt",
    "Cleanliness": "✨ Rất sạch sẽ",
    "Service": "😊 Dịch vụ tốt",
    "Facilities": "🏨 Tiện nghi tốt",
    "Value_for_money": "💰 Đáng giá tiền",
}


def _extract_highlight_tags(row, max_tags=6):
    """Trích 1 nhóm tag ngắn (tiện ích + tiêu chí điểm nổi bật) để hiển thị
    dạng nhiều pill nhỏ ngay dưới địa chỉ — thay vì chỉ 1 badge "Nổi bật" duy
    nhất, giúp người dùng scan nhanh đặc điểm khách sạn giống cách app tham
    khảo hiển thị "Đặc điểm nổi bật"."""
    tags = []
    desc = str(row.get("Hotel_Description", "") or "").lower()
    for kw, label in AMENITY_KEYWORDS:
        if kw in desc and label not in tags:
            tags.append(label)
        if len(tags) >= max_tags:
            return tags
    for col, label in SCORE_TAGS.items():
        val = row.get(col, np.nan)
        if pd.notna(val) and val >= SCORE_TAG_THRESHOLD and label not in tags:
            tags.append(label)
        if len(tags) >= max_tags:
            break
    return tags


def render_hotel_card(row, extra_label=None, extra_value=None, show_description=True,
                       show_reviews=True, key_suffix="", is_reference=False, position=None,
                       match_score_pct=None, match_score_text=None):
    name = row.get("Hotel_Name", "N/A")
    star_rank = row.get("Hotel_Rank", "")
    addr = row.get("Hotel_Address", "")
    score = row.get("Total_Score", np.nan)

    if pd.notna(score):
        tier_label, tier_color = _score_tier(float(score))
        score_pill = f'<span class="badge-score" style="background-color:{tier_color}">{tier_label} ({score:.2f}/10)</span>'
    else:
        score_pill = '<span class="badge-outline">📊 Chưa có đánh giá</span>'

    # Tự động lấy điểm phù hợp cho pill nếu người gọi không truyền thẳng vào
    # (vd. kết quả từ CBF luôn có sẵn cột "_sim_score" 0-100).
    if match_score_pct is None and pd.notna(row.get("_sim_score", np.nan)):
        match_score_pct = float(row["_sim_score"])
        match_score_text = match_score_text or f"🎯 Phù hợp {match_score_pct:.0f}%"

    n_reviews = row.get("comments_count", np.nan)
    reviews_badge = ""
    if pd.notna(n_reviews) and n_reviews > 0:
        reviews_badge = f'<span class="badge-outline">💬 {int(n_reviews)} đánh giá</span>'

    # Nhiều tag đặc điểm nổi bật (tiện ích + tiêu chí điểm cao) thay vì chỉ 1
    # badge "Nổi bật" duy nhất như trước.
    highlight_tags = _extract_highlight_tags(row)
    tags_html = "".join(f'<span class="badge-tag">{t}</span>' for t in highlight_tags)

    hotel_id_val = str(row.get("Hotel_ID", row.get("hotel_id_str", "")))
    has_id = bool(hotel_id_val) and hotel_id_val != "nan"
    saved_ids = st.session_state.setdefault("saved_hotel_ids", set())
    is_saved = has_id and hotel_id_val in saved_ids
    img_path = get_hotel_image(hotel_id_val, name) if has_id else None

    with st.container():
        extra_badge = f'<span class="badge-outline">{extra_label}: {extra_value}</span>' if extra_label else ''
        # Nền card giữ TRẮNG/nhạt (không tô cả mảng màu — từng bị phản hồi là
        # "chói"), CHỈ dùng viền trái + 1 pill nhỏ để phân biệt khách sạn HIỆN
        # TẠI (viền xanh) với khách sạn GỢI Ý (viền đỏ cam mặc định) — tinh tế
        # hơn nhưng vẫn đủ rõ.
        card_type_class = "reference" if is_reference else ""
        current_pill = '<span class="pill-current">📍 Đang xem</span>' if is_reference else ''

        # Không đánh số thứ hạng trước tên khách sạn nữa (bỏ theo yêu cầu) —
        # `position` vẫn được nhận vào để tương thích ngược, chỉ không render.

        # Khi CÓ ảnh minh hoạ, điểm phù hợp/điểm đánh giá được hiển thị TO ở
        # cột riêng bên phải (xem col_stat bên dưới) — nên KHÔNG lặp lại pill
        # điểm số/độ phù hợp trong thân card nữa để tránh trùng lặp thông tin.
        # match_pill/score_pill_inline chỉ dùng cho layout KHÔNG có ảnh.
        match_pill = ""
        score_pill_inline = ""
        if not img_path:
            if match_score_pct is not None and pd.notna(match_score_pct):
                label_txt = match_score_text or f"🎯 Phù hợp {match_score_pct:.0f}%"
                match_pill = f'<span class="pill-match">{label_txt}</span>'
            score_pill_inline = score_pill

        card_html = (
            f'<div class="hotel-card {card_type_class}">'
            f'<div class="hotel-card-toprow">{match_pill}{current_pill}</div>'
            f'<h4>🏨 {name}</h4> <span class="badge-outline">⭐ {star_rank}</span>'
            f'<p style="margin:6px 0 8px 0; color:gray; font-size:0.85rem;">📍 {addr}</p>'
            f'{tags_html}'
            f'<div style="margin-top:6px;">{score_pill_inline}{reviews_badge}{extra_badge}</div>'
            '</div>'
        )

        # Bọc TOÀN BỘ card + 2 expander bên dưới vào chung 1 cột (col_main), tim
        # nằm ở cột hẹp riêng (col_heart) ngay bên cạnh — Streamlit luôn căn 2
        # cột thẳng đỉnh với nhau, nên tim tự nhiên nằm ngang hàng đầu card
        # (không cần CSS tính toán tọa độ, vốn phụ thuộc cấu trúc DOM nội bộ
        # dễ đổi giữa các phiên bản Streamlit). Card và expander giờ cùng nằm
        # trong col_main nên LUÔN cùng chiều rộng, không còn lệch mép nữa.
        if has_id:
            col_main, col_heart = st.columns([18, 1])
        else:
            col_main, col_heart = st.container(), None

        with col_main:
            if img_path:
                # Có ảnh minh hoạ -> layout 2 cột: TRÁI là card thông tin
                # (rộng, đủ chỗ cho tên/địa chỉ/tag), PHẢI: ảnh + độ phù hợp/
                # điểm đánh giá GỘP CHUNG 1 khối HTML duy nhất (không dùng
                # st.image nữa — widget đó tự thêm khung/margin riêng của
                # Streamlit, không khống chế chính xác được bằng CSS, gây
                # lệch viền trên với card). Nhúng ảnh base64 thẳng vào HTML
                # thì mép trên của ảnh luôn NGANG với mép trên của card.
                col_info, col_stat = st.columns([2.3, 1.05])
                with col_info:
                    st.markdown(card_html, unsafe_allow_html=True)
                with col_stat:
                    stat_lines = []
                    if match_score_pct is not None and pd.notna(match_score_pct):
                        stat_lines.append(("Độ phù hợp", f"{match_score_pct:.0f}%", "#D62839"))
                    if pd.notna(score):
                        _, tier_color = _score_tier(float(score))
                        stat_lines.append(("Điểm đánh giá", f"{score:.2f}/10", tier_color))
                    stat_html = "".join(
                        f'<div style="margin-top:8px;">'
                        f'<div style="font-size:0.75rem; color:gray;">{lbl}</div>'
                        f'<div style="font-size:1.3rem; font-weight:800; color:{clr};">{val}</div>'
                        f'</div>'
                        for lbl, val, clr in stat_lines
                    )
                    img_b64 = _image_to_base64(img_path)
                    stat_col_html = (
                        f'<div style="text-align:right;">'
                        f'<img src="{img_b64}" style="width:100%; height:90px; object-fit:cover; '
                        f'border-radius:10px; display:block; margin:0;">'
                        f'{stat_html}'
                        '</div>'
                    )
                    st.markdown(stat_col_html, unsafe_allow_html=True)
            else:
                st.markdown(card_html, unsafe_allow_html=True)

            # Gộp "Mô tả" + "Điểm chi tiết" vào chung 1 expander (thay vì 2
            # expander riêng) để giảm số lần bấm cần thiết khi người dùng
            # muốn xem đầy đủ thông tin của 1 khách sạn trong danh sách kết quả.
            desc = row.get("Hotel_Description", "")
            has_desc = show_description and isinstance(desc, str) and desc.strip()
            detail_scores = {SCORE_LABELS[c]: row.get(c, np.nan) for c in DETAIL_SCORE_COLS}
            detail_scores = {k: v for k, v in detail_scores.items() if pd.notna(v)}
            if has_desc or detail_scores:
                with st.expander("📄 Mô tả & điểm chi tiết"):
                    if has_desc:
                        st.write(desc[:600] + ("..." if len(desc) > 600 else ""))
                    if detail_scores:
                        if has_desc:
                            st.divider()
                        cols = st.columns(len(detail_scores))
                        for col, (label, val) in zip(cols, detail_scores.items()):
                            col.metric(label, f"{val:.2f}")

            if show_reviews:
                reviews_sample = get_sample_reviews(hotel_id_val)
                if not reviews_sample.empty:
                    with st.expander(f"💬 Xem đánh giá thật của khách ({len(reviews_sample)} mẫu)"):
                        for _, rv in reviews_sample.sort_values("Score_num", ascending=False).iterrows():
                            score_rv = rv.get("Score_num", np.nan)
                            nat = rv.get("Nationality", "")
                            date = rv.get("Review Date", "")
                            body = str(rv.get("Body", "")).strip()
                            if len(body) > 350:
                                body = body[:350] + "..."
                            icon = "🟢" if pd.notna(score_rv) and score_rv >= 8 else (
                                "🔴" if pd.notna(score_rv) and score_rv < 6 else "🟡")
                            score_disp = f"{score_rv:.2f}/10" if pd.notna(score_rv) else "?"
                            st.markdown(f"{icon} **{score_disp}** — {nat} · _{date}_")
                            st.caption(body)
                            st.divider()

        if col_heart is not None:
            with col_heart:
                heart_icon = "❤️" if is_saved else "🤍"
                help_text = "Bỏ lưu khách sạn này" if is_saved else "Lưu khách sạn này"
                if st.button(heart_icon, key=f"save_btn_{key_suffix}_{hotel_id_val}", help=help_text):
                    if is_saved:
                        saved_ids.discard(hotel_id_val)
                    else:
                        saved_ids.add(hotel_id_val)
                    st.rerun()


def radar_chart(hotel_row, system_avg, title="So sánh với trung bình hệ thống"):
    cats = [SCORE_LABELS[c] for c in DETAIL_SCORE_COLS]
    hotel_vals = [hotel_row[c] for c in DETAIL_SCORE_COLS]
    avg_vals = [system_avg[c] for c in DETAIL_SCORE_COLS]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=hotel_vals, theta=cats, fill="toself", name="Khách sạn này"))
    fig.add_trace(go.Scatterpolar(r=avg_vals, theta=cats, fill="toself", name="Trung bình hệ thống",
                                   opacity=0.6))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                       showlegend=True, title=title, height=430)
    return fig


UTS_KEEP_TAGS = {"N", "Np", "Nc", "A"}  # danh từ (thường/riêng/loại) + tính từ — nơi mang nghĩa mô tả nhiều nhất
MAX_REVIEWS_FOR_KEYWORDS = 400  # giới hạn số review đưa vào bóc tách để tránh chậm trên Streamlit Cloud

# Dữ liệu Agoda Nha Trang có RẤT NHIỀU review viết bằng tiếng Anh (khách quốc
# tế) lẫn với review tiếng Việt trong cùng 1 khách sạn. underthesea là công cụ
# NLP cho tiếng Việt — khi chạy pos_tag() trên câu tiếng Anh, nó không hiểu
# ngữ pháp tiếng Anh nên gán nhãn từ loại khá tùy tiện, khiến nhiều stopword
# tiếng Anh ("the", "to", "was", "is"...) bị lọt qua vì chúng không có trong
# `vietnamese-stopwords.txt`. Đây chính là lý do biểu đồ từ khóa trước đó toàn
# ra "the/to/and/is/was" thay vì từ có nghĩa — KHÔNG phải lỗi từ notebook.
# Cách sửa: nhận diện ngôn ngữ của TỪNG review theo chữ cái có dấu tiếng Việt,
# rồi định tuyến qua đúng pipeline (tiếng Việt -> underthesea; tiếng Anh ->
# tokenize + loại stopword tiếng Anh riêng).
VN_DIACRITIC_CHARS = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")

ENGLISH_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "from", "by", "as", "that", "this", "these",
    "those", "it", "its", "i", "we", "you", "he", "she", "they", "them", "his", "her", "their",
    "our", "your", "my", "me", "us", "very", "so", "too", "not", "no", "yes", "just", "also",
    "than", "then", "there", "here", "which", "what", "who", "whom", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "only",
    "own", "same", "can", "will", "would", "should", "could", "do", "does", "did", "have", "has",
    "had", "having", "if", "because", "while", "during", "before", "after", "above", "below",
    "up", "down", "out", "off", "over", "under", "again", "once", "get", "got", "one", "im",
}

# Từ viết tắt/chat tiếng Việt không mang nghĩa mô tả rõ ràng (dù đôi khi bị gán
# nhãn N/A do văn phong review không dấu/viết tắt) — loại thêm để bảng từ khóa
# "sạch" hơn, đúng tinh thần ảnh mẫu bạn gửi (chỉ giữ từ/cụm từ có nghĩa thật).
VN_NOISE_WORDS = {
    "tí", "oke", "ok", "okie", "ko", "k", "dc", "đc", "vs", "z", "r", "ạ", "nha", "nhé",
    "ơi", "nè", "nhỉ", "hehe", "haha", "hihi", "kh", "v", "vn", "sđt", "sdt",
}


def _is_vietnamese_text(text: str) -> bool:
    return any(ch in VN_DIACRITIC_CHARS for ch in text.lower())


def _is_valid_keyword(w_key: str) -> bool:
    if len(w_key) <= 1 or not _HAS_LETTER_RE.search(w_key):
        return False
    if w_key in STOPWORDS or w_key in ENGLISH_STOPWORDS or w_key in VN_NOISE_WORDS:
        return False
    # Cụm nhiều từ: nếu 1 trong các thành phần là stopword/noise thì cả cụm
    # thường cũng không còn nhiều ý nghĩa mô tả -> loại luôn cả cụm.
    parts = w_key.split()
    if any(p in STOPWORDS or p in VN_NOISE_WORDS for p in parts):
        return False
    return True


# Chỉ nhận từ khóa có ÍT NHẤT 1 chữ cái (a-z hoặc có dấu) — loại các "từ khóa"
# thực chất là dấu câu dính lại (vd. "." bị underthesea tách dính vào từ kế
# bên) từng lọt vào biểu đồ ở bản trước.
_HAS_LETTER_RE = re.compile(r"[a-zà-ỹ]")


@st.cache_data(show_spinner=False)
def _extract_keywords_mixed_lang(bodies: tuple, top_n: int) -> pd.DataFrame:
    """Trích từ khóa cho CẢ review tiếng Việt lẫn tiếng Anh, mỗi review được
    định tuyến qua đúng pipeline theo ngôn ngữ của chính nó.

    Với tiếng Việt: thay vì chỉ đếm TỪNG danh từ/tính từ rời rạc (dễ ra kết
    quả vụn như "nhân" / "viên" tách rời), GHÉP mỗi Danh từ đứng ngay trước 1
    Tính từ thành 1 CỤM TỪ có nghĩa hoàn chỉnh — đúng kiểu "phòng đẹp",
    "nhân viên nhiệt tình", "chất lượng tốt" như trong ảnh mẫu bạn gửi. Từ/cụm
    không ghép được vẫn được giữ lại riêng lẻ (vd. "tuyệt vời", "hồ bơi")."""
    counter = Counter()
    for text in bodies:
        if not isinstance(text, str) or not text.strip():
            continue
        if _is_vietnamese_text(text):
            try:
                tagged = uts_pos_tag(text)
            except Exception:
                continue
            n = len(tagged)
            used = [False] * n
            i = 0
            while i < n - 1:
                w1, t1 = tagged[i]
                w2, t2 = tagged[i + 1]
                if t1 in ("N", "Np", "Nc") and t2 == "A":
                    phrase = f"{w1.strip().lower()} {w2.strip().lower()}"
                    if _is_valid_keyword(phrase):
                        counter[phrase] += 1
                    used[i] = used[i + 1] = True
                    i += 2
                    continue
                i += 1
            for idx, (word, tag) in enumerate(tagged):
                if used[idx] or tag not in UTS_KEEP_TAGS:
                    continue
                w_key = word.strip().lower()
                if _is_valid_keyword(w_key):
                    counter[w_key] += 1
        else:
            for w in re.findall(r"[a-z]+", text.lower()):
                if len(w) <= 2 or w in ENGLISH_STOPWORDS:
                    continue
                counter[w] += 1
    return pd.DataFrame(counter.most_common(top_n), columns=["Từ khóa", "Số lần"])


def top_keywords(df, hotel_id, sentiment="positive", top_n=20):
    sub = df if hotel_id is None else df[df["Hotel ID"] == hotel_id]
    mask = sub["is_positive"] if sentiment == "positive" else sub["is_negative"]

    if HAS_UNDERTHESEA and "Body" in sub.columns:
        bodies = sub.loc[mask, "Body"].dropna().astype(str)
        if len(bodies) > MAX_REVIEWS_FOR_KEYWORDS:
            bodies = bodies.sample(MAX_REVIEWS_FOR_KEYWORDS, random_state=42)
        result = _extract_keywords_mixed_lang(tuple(bodies.tolist()), top_n)
        if not result.empty:
            return result
        # rơi về cách cũ nếu không trích được từ khóa nào (vd. lỗi model)

    # Cách cũ (dự phòng khi không có underthesea): đếm token đã basic_clean_text
    tokens = " ".join(sub.loc[mask, "Body_clean"].dropna()).split()
    tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS and t not in VN_NOISE_WORDS]
    counter = Counter(tokens)
    return pd.DataFrame(counter.most_common(top_n), columns=["Từ khóa", "Số lần"])


# =============================================================================
# 6. SIDEBAR – ĐIỀU HƯỚNG
# =============================================================================
with st.sidebar:
    st.markdown("## 🏨 Agoda Recommender")
    st.caption("Hệ thống gợi ý khách sạn – Nha Trang")
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGE_HOME
    if "saved_hotel_ids" not in st.session_state:
        st.session_state["saved_hotel_ids"] = set()
    # Streamlit không cho set lại session_state của 1 widget SAU KHI widget đó
    # đã được khởi tạo trong cùng lượt chạy -> mọi nơi muốn "điều hướng bằng
    # nút bấm" (vd: các nút ở Trang chủ) đều phải ghi vào "nav_page_override"
    # trước, rồi rerun; giá trị override được áp dụng ở đây, TRƯỚC khi widget
    # st.radio (key="nav_page") được tạo ra.
    if st.session_state.get("nav_page_override") is not None:
        st.session_state["nav_page"] = st.session_state.pop("nav_page_override")

    def _nav_label(opt):
        # Chỉ đổi CHỮ hiển thị, không đổi giá trị thật của option (PAGE_SAVED) —
        # nếu đổi giá trị thật thì st.radio sẽ báo lỗi lệch giữa lựa chọn đang
        # lưu trong session_state và danh sách option mỗi khi số lượng đã lưu
        # thay đổi.
        if opt == PAGE_SAVED:
            return f"{opt} ({len(st.session_state.get('saved_hotel_ids', set()))})"
        return opt

    page = st.radio("Điều hướng", NAV_PAGES, key="nav_page", label_visibility="collapsed",
                     format_func=_nav_label)

    cf_model_label = cf_artifacts[4]["model_name"] if cf_artifacts is not None else "Chưa xác định (thiếu artifacts)"
    st.markdown(
        textwrap.dedent(f"""\
        <div class="sidebar-footer">
        👥 <b>Nhóm thực hiện:</b><br>
        &nbsp;&nbsp;- Nguyễn Phạm Nguyệt An (<a href="mailto:npnguyetan@gmail.com">npnguyetan@gmail.com</a>)<br>
        &nbsp;&nbsp;- Phan Trung Phúc (<a href="mailto:phantrungphuc72@gmail.com">phantrungphuc72@gmail.com</a>)<br>
        🎓 Đồ án tốt nghiệp Data Science<br>
        &nbsp;&nbsp;&nbsp;Topic: Recommender System (Agoda)<br>
        📅 Thiết kế: Tháng 08/2026<br>
        📦 Nguồn dữ liệu: hotel_info.csv, hotel_comments.csv (Agoda – Nha Trang)<br>
        🧠 Mô hình: TF-IDF (nội dung) · {cf_model_label} (cộng đồng)
        </div>
        """),
        unsafe_allow_html=True,
    )

if hotel_df is None:
    st.error(
        "⚠️ Không tìm thấy dữ liệu khách sạn. Hãy đặt file `hotel_info_cleaned.csv` "
        "(hoặc `hotel_info.csv`) vào thư mục `data/` cạnh file `app.py`. "
        "Xem hướng dẫn trong `export_artifacts_for_streamlit.py` để xuất dữ liệu từ notebook."
    )
    st.stop()

vectorizer, tfidf_matrix, cbf_sim_matrix = build_cbf_model(hotel_df)


# =============================================================================
# 7. TRANG: TRANG CHỦ
# =============================================================================
if page == PAGE_HOME:
    render_page_banner(
        "🏨 Agoda Hotel Advisor",
        "Hệ thống gợi ý khách sạn &amp; phân tích insight · Dựa trên dữ liệu Agoda thực tế tại Nha Trang, Việt Nam",
    )
    st.write("")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🏨 Số khách sạn", f"{hotel_df['Hotel_ID'].nunique():,}")
    if comments_df is not None:
        col2.metric("💬 Số lượt đánh giá", f"{len(comments_df):,}")
        col3.metric("🏙️ Khách sạn có review", f"{comments_df['Hotel ID'].nunique():,}")
    else:
        col2.metric("💬 Số lượt đánh giá", "—")
        col3.metric("🏙️ Khách sạn có review", "—")
    col4.metric("⭐ Điểm trung bình hệ thống", f"{hotel_df['Total_Score'].mean():.2f}/10")

    st.write("")
    st.subheader("Bạn muốn làm gì?")

    def _render_home_cta(title_html, desc, button_label, button_key, target_page):
        # Bọc tiêu đề + mô tả trong 1 khối HTML DUY NHẤT với min-height cố định
        # -> cả 3 card cao bằng nhau bất kể độ dài chữ khác nhau, nên 3 nút bên
        # dưới luôn nằm ngang hàng (trước đây card 2 tiêu đề dài xuống 2 dòng
        # khiến nút bị lệch xuống thấp hơn 2 card còn lại).
        html = (
            '<div class="cta-card">'
            f'<div class="cta-card-title">{title_html}</div>'
            f'<div class="cta-card-desc">{desc}</div>'
            '</div>'
        )
        st.markdown(html, unsafe_allow_html=True)
        if st.button(button_label, key=button_key, use_container_width=True):
            st.session_state["nav_page_override"] = target_page
            st.rerun()

    ca, cb, cc = st.columns(3)
    with ca:
        _render_home_cta(
            "🏖️ Gợi ý theo Sở thích?",
            "Chọn 1 khách sạn bạn ưng ý, hoặc mô tả điều bạn muốn — hệ thống tìm các lựa chọn tương tự.",
            "👉 Gợi ý theo Sở thích", "home_go_cbf", PAGE_CBF,
        )
    with cb:
        _render_home_cta(
            "🤝 Gợi ý theo gu tương tự?",
            "Cho chúng tôi biết một chút về bạn — hệ thống tìm khách sạn được khách có gu giống bạn đánh giá cao.",
            "👉 Gợi ý theo Khách hàng tương tự", "home_go_cf", PAGE_CF,
        )
    with cc:
        _render_home_cta(
            "🏨 Bạn là chủ khách sạn?",
            "Xem điểm mạnh/yếu, đặc điểm khách hàng và từ khóa nhận xét cho khách sạn của bạn.",
            "👉 Xem Insight khách sạn", "home_go_insight", PAGE_INSIGHT,
        )

    st.divider()
    st.subheader("🎯 Mục tiêu dự án (Business Objective)")
    st.markdown(
        """
Agoda là nền tảng đặt phòng trực tuyến toàn cầu. Giả định Agoda **chưa có hệ thống gợi ý**
khách sạn/resort phù hợp cho người dùng tại khu vực Nha Trang. Dự án xây dựng một hệ thống
gồm ba nội dung chính:

1. **Gợi ý theo Sở thích** (kỹ thuật: Content-Based Filtering) – gợi ý khách sạn dựa trên nội
   dung mô tả (loại hình, hạng sao, tiện ích...) tương tự với khách sạn/từ khóa người dùng quan tâm.
2. **Gợi ý theo Khách hàng tương tự** (kỹ thuật: Collaborative Filtering) – gợi ý khách sạn dựa
   trên hành vi đánh giá của những khách hàng có "gu" tương tự nhau (Matrix Factorization: học
   1 vector đặc trưng ẩn cho từng khách hàng & từng khách sạn, dự đoán điểm bằng tích vô hướng
   của 2 vector đó).
3. **Insight cho chủ khách sạn** – phân tích dữ liệu đánh giá để giúp chủ khách sạn hiểu rõ
   điểm mạnh, điểm cần cải thiện và đặc điểm khách hàng của mình.
        """
    )

    st.subheader("🧠 Mô hình sử dụng")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**🔎 Gợi ý theo Sở thích (Content-Based Filtering)**")
        st.markdown(
            "- TF-IDF (n-gram 1–2) + Cosine Similarity trên `Hotel_Description`\n"
            "- Đối chiếu thêm với Gensim TF-IDF/SparseMatrixSimilarity để kiểm chứng kết quả\n"
            "- Không phụ thuộc dữ liệu review ⇒ hoạt động tốt cả với khách sạn mới (cold-start item)"
        )
    with m2:
        st.markdown("**🤝 Gợi ý theo Khách hàng tương tự (Collaborative Filtering)**")
        st.markdown(
            "- Huấn luyện trên `User_Proxy_ID` (Reviewer_Name + Nationality + Group_Name)\n"
            "- Model: **Matrix Factorization (SGD, tự cài đặt bằng numpy)** — mô hình học máy "
            "truyền thống, không phụ thuộc thư viện ngoài, dễ triển khai\n"
            "- Học 1 vector đặc trưng ẩn (latent factor) cho từng khách hàng & từng khách sạn, "
            "dự đoán điểm = trung bình toàn hệ thống + độ lệch riêng của user/hotel + tích vô hướng "
            "2 vector\n"
            "- Ứng dụng chỉ dùng **kết quả đã huấn luyện sẵn** (numpy), không train lại lúc phục vụ"
        )

    st.divider()
    st.subheader("🗺️ Quy trình thực hiện dự án")
    crisp_steps = [
        ("🎯", "Business Understanding",
         "Xác định mục tiêu: xây hệ thống gợi ý khách sạn & phân tích insight cho khu vực Nha Trang, "
         "dựa trên dữ liệu đánh giá thực tế từ Agoda."),
        ("🔍", "Data Understanding",
         "Khảo sát 740 khách sạn và hơn 31.000 lượt đánh giá thực (sau khi loại bỏ ~61% dòng trùng "
         "lặp), phát hiện đặc điểm quan trọng: thang điểm hiếm khi dưới 6/10, review đa ngôn ngữ."),
        ("🧹", "Data Preparation",
         "Làm sạch văn bản tiếng Việt (teencode, emoji, stopword), chuẩn hoá điểm số và các trường "
         "dữ liệu phụ trợ (ngày, số đêm ở, nhóm khách) để phục vụ mô hình hoá."),
        ("🤖", "Modeling",
         "Xây dựng 3 thành phần chính: gợi ý theo nội dung (Content-Based), gợi ý theo khách hàng "
         "tương tự (Collaborative Filtering), và phân tích insight cho chủ khách sạn."),
        ("✅", "Evaluation",
         "So sánh và lựa chọn phương án mô hình phù hợp nhất dựa trên độ chính xác dự đoán trên tập "
         "dữ liệu kiểm tra."),
        ("🚀", "Deployment",
         "Đóng gói toàn bộ hệ thống thành ứng dụng web tương tác này (Streamlit), sẵn sàng trải nghiệm trực tiếp."),
    ]
    grid1, grid2, grid3 = st.columns(3)
    grid_cols = [grid1, grid2, grid3]
    for i, (icon, title, desc) in enumerate(crisp_steps):
        with grid_cols[i % 3]:
            st.markdown(
                f'<div class="crisp-step"><div class="crisp-step-title">{icon} {title}</div>'
                f'<div class="crisp-step-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    st.info(
        "👉 Dùng thanh điều hướng bên trái (hoặc các nút phía trên) để trải nghiệm: "
        "**Gợi ý theo Sở thích**, **Gợi ý theo Khách hàng tương tự** và **Insight cho chủ khách sạn**."
    )
    st.caption(
        "⚠️ Dữ liệu được thu thập từ các đánh giá công khai trên Agoda, chỉ phục vụ mục đích học "
        "tập trong khuôn khổ đồ án, không dùng cho mục đích thương mại."
    )


# =============================================================================
# 8. TRANG: GỢI Ý THEO SỞ THÍCH (Content-Based Filtering)
# =============================================================================
elif page == PAGE_CBF:
    render_page_banner(
        "🔎 Gợi ý khách sạn theo Sở thích của bạn",
        "Tìm khách sạn theo một nơi bạn từng thích, hoặc theo mô tả những gì bạn đang tìm kiếm.",
    )

    tab1, tab2 = st.tabs(["🏨 Tôi thích một khách sạn — tìm khách sạn tương tự",
                           "✍️ Mô tả bằng từ khóa những gì tôi muốn"])

    # --- Tab 1: tìm khách sạn tương tự 1 khách sạn có sẵn ----------------------
    with tab1:
        hotel_id = hotel_selectbox("Chọn một khách sạn bạn thích:", hotel_df, key="cbf_pick")
        top_n = persistent_number_input("Số lượng gợi ý", key="cbf_topn1", min_value=3, max_value=15, default_value=6)

        col_search1, col_clear1 = st.columns([3, 1])
        with col_search1:
            if st.button("🔍 Tìm khách sạn tương tự", type="primary", use_container_width=True):
                st.session_state["cbf1_searched"] = True
                st.session_state["cbf1_hotel_id"] = hotel_id
        with col_clear1:
            render_clear_filters_button(
                "🧹 Xóa bộ lọc",
                exact_keys=("cbf_topn1", "cbf1_searched", "cbf1_hotel_id"),
                prefixes=("cbf1_",),
                button_key="clear_cbf1",
            )

        # Dùng session_state để "khóa" kết quả đã tìm — nếu không, việc mở
        # expander lọc thêm/expander mô tả bên dưới sẽ khiến Streamlit rerun và
        # kết quả biến mất do st.button() chỉ trả True đúng lượt bấm.
        if st.session_state.get("cbf1_searched"):
            search_hotel_id = st.session_state.get("cbf1_hotel_id", hotel_id)
            base_row = hotel_df.loc[hotel_df["Hotel_ID"] == search_hotel_id].iloc[0]
            st.markdown("**Khách sạn gốc:**")
            render_hotel_card(base_row, show_reviews=False, key_suffix="cbf1_base", is_reference=True)

            candidates = recommend_by_hotel(hotel_df, cbf_sim_matrix, search_hotel_id)
            filtered = apply_secondary_filters(candidates, "cbf1")
            results = filtered.head(top_n)
            st.caption(f"Sau khi lọc còn {len(filtered)} khách sạn phù hợp — hiển thị tối đa {top_n}.")
            st.markdown(f"**Top {len(results)} khách sạn tương tự:**")
            if results.empty:
                st.warning("Không tìm thấy khách sạn tương tự với bộ lọc hiện tại.")
            for i, (_, row) in enumerate(results.iterrows()):
                render_hotel_card(row, key_suffix=f"cbf1_{i}", position=i + 1)

    # --- Tab 2: tìm theo mô tả từ khóa tự do -----------------------------------
    with tab2:
        query = st.text_input(
            "Mô tả nơi bạn muốn ở (VD: 'resort gần biển có hồ bơi view đẹp cho gia đình')",
            key="cbf2_query_input",
        )
        top_n2 = persistent_number_input("Số lượng gợi ý", key="cbf_topn2", min_value=3, max_value=15, default_value=6)

        col_search2, col_clear2 = st.columns([3, 1])
        with col_search2:
            if st.button("🔍 Tìm khách sạn phù hợp", type="primary", use_container_width=True):
                if not query.strip():
                    st.warning("Vui lòng nhập mô tả trước.")
                    st.session_state["cbf2_searched"] = False
                else:
                    st.session_state["cbf2_searched"] = True
                    st.session_state["cbf2_query"] = query
        with col_clear2:
            render_clear_filters_button(
                "🧹 Xóa bộ lọc",
                exact_keys=("cbf_topn2", "cbf2_query_input", "cbf2_query", "cbf2_searched"),
                prefixes=("cbf2_",),
                button_key="clear_cbf2",
            )

        if st.session_state.get("cbf2_searched"):
            search_query = st.session_state.get("cbf2_query", query)
            candidates = recommend_by_keywords(hotel_df, vectorizer, tfidf_matrix, search_query)
            if candidates.empty:
                st.warning("Không tìm thấy khách sạn phù hợp với mô tả này.")
            else:
                filtered = apply_secondary_filters(candidates, "cbf2")
                results = filtered.head(top_n2)
                st.caption(f"Sau khi lọc còn {len(filtered)} khách sạn phù hợp — hiển thị tối đa {top_n2}.")
                st.markdown(f"**Top {len(results)} khách sạn phù hợp với yêu cầu của bạn:**")
                if results.empty:
                    st.warning("Không có khách sạn nào khớp với bộ lọc hiện tại.")
                for i, (_, row) in enumerate(results.iterrows()):
                    render_hotel_card(row, key_suffix=f"cbf2_{i}", position=i + 1)


# =============================================================================
# 9. TRANG: GỢI Ý THEO KHÁCH HÀNG TƯƠNG TỰ (Collaborative Filtering)
# =============================================================================
elif page == PAGE_CF:
    render_page_banner(
        "🤝 Gợi ý khách sạn theo Khách hàng tương tự",
        "Cho chúng tôi biết một chút về bạn — hệ thống tìm khách sạn được những khách có gu tương tự đánh giá cao.",
    )

    if cf_artifacts is None:
        st.warning(
            "⚠️ Chưa có artifacts của mô hình Collaborative Filtering trong thư mục `data/` "
            "(`cf_user_factors.csv`, `cf_item_factors.csv`, `model_info.csv`, "
            "`hotel_idx_map.csv`, `user_idx_map.csv`).\n\n"
            "Hãy chạy đoạn code trong `export_artifacts_for_streamlit.py` ở cuối notebook "
            "(sau khi huấn luyện xong cả 2 mô hình CF) để xuất các file này."
        )
    else:
        uf, itf, hotel_idx_map, user_idx_map, model_info = cf_artifacts
        user_idx_map_valid = user_idx_map.dropna(subset=["reviewer_name", "nationality", "group_name"]).copy()
        nationalities = sorted(user_idx_map_valid["nationality"].astype(str).str.strip().unique().tolist())
        group_names = sorted(user_idx_map_valid["group_name"].astype(str).str.strip().unique().tolist())

        st.info(
            "💡 Hãy mô tả nhanh về bạn, hệ thống sẽ tìm nhóm khách hàng có hồ sơ gần giống bạn nhất "
            "trong dữ liệu quá khứ để gợi ý."
        )

        # Danh sách tên để chọn (chỉ mang tính hiển thị/chào hỏi, KHÔNG dùng để
        # đối sánh dữ liệu) — lấy từ tên khách hàng thật trong dữ liệu, giới hạn
        # 300 tên phổ biến nhất (theo tổng số lượt đánh giá) để dropdown gọn, dễ tìm.
        name_counts = (
            user_idx_map_valid.assign(_name=user_idx_map_valid["reviewer_name"].astype(str).str.strip().str.title())
            .groupby("_name")["n_ratings"].sum().sort_values(ascending=False).head(300)
        )
        display_name_options = ["(Không chọn)"] + sorted(name_counts.index.tolist())

        c1, c2, c3 = st.columns(3)
        with c1:
            display_name = persistent_selectbox("Tên hiển thị (không bắt buộc)", display_name_options, key="cf_name")
            if display_name == "(Không chọn)":
                display_name = ""
        with c2:
            sel_nat = persistent_selectbox("Quốc tịch", nationalities, key="cf_nat")
        with c3:
            sel_group = persistent_selectbox("Hình thức đi", group_names, key="cf_group")
        top_n = persistent_number_input("Số lượng gợi ý", key="cf_topn", min_value=3, max_value=15, default_value=6)

        col_search_cf, col_clear_cf = st.columns([3, 1])
        with col_search_cf:
            if st.button("🤝 Tìm khách sạn phù hợp với bạn", type="primary", use_container_width=True):
                st.session_state["cf_searched"] = True
                st.session_state["cf_search_ctx"] = (sel_nat, sel_group, display_name)
        with col_clear_cf:
            render_clear_filters_button(
                "🧹 Xóa bộ lọc",
                exact_keys=("cf_topn", "cf_name", "cf_nat", "cf_group", "cf_searched", "cf_search_ctx"),
                prefixes=("cf1_",),
                button_key="clear_cf",
            )

        if st.session_state.get("cf_searched"):
            ctx_nat, ctx_group, ctx_name = st.session_state.get(
                "cf_search_ctx", (sel_nat, sel_group, display_name)
            )
            matched = user_idx_map_valid[
                (user_idx_map_valid["nationality"].astype(str).str.strip().str.lower() == ctx_nat.strip().lower())
                & (user_idx_map_valid["group_name"].astype(str).str.strip().str.lower() == ctx_group.strip().lower())
            ]

            if matched.empty:
                st.warning(
                    "Chưa đủ dữ liệu khách hàng có hồ sơ giống bạn (quốc tịch + hình thức đi này) "
                    "để gợi ý riêng — hãy thử lựa chọn khác."
                )
            else:
                factor_cols = [c for c in uf.columns if c not in ("user_idx", "bias")]
                matched_vec = matched.merge(uf, on="user_idx", how="left").dropna(subset=factor_cols)

                if matched_vec.empty:
                    st.warning("Không tìm được vector đặc trưng phù hợp cho nhóm khách hàng này.")
                else:
                    # Vector "khách hàng giả lập" = trung bình có trọng số (theo số
                    # lượt đánh giá) của TẤT CẢ khách hàng thật trong dữ liệu có
                    # cùng Quốc tịch + Hình thức đi — tránh việc gán nhầm 1 cá nhân
                    # cụ thể cho người dùng, đồng thời tận dụng được tín hiệu
                    # "cộng đồng" đúng tinh thần Collaborative Filtering.
                    weights = matched_vec["n_ratings"].astype(float).values
                    weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(weights)) / len(weights)
                    user_vec = (matched_vec[factor_cols].values * weights[:, None]).sum(axis=0)
                    bias_vals = matched_vec["bias"].fillna(0).values if "bias" in matched_vec.columns else np.zeros(len(matched_vec))
                    user_bias = float((bias_vals * weights).sum())
                    n_matched = len(matched_vec)
                    total_ratings = int(matched_vec["n_ratings"].sum())

                    greet = f"{ctx_name.strip()}, " if ctx_name and ctx_name.strip() else ""
                    st.markdown(
                        f"**Xin chào {greet}đây là hồ sơ khách hàng gần giống bạn nhất:** "
                        f"🌏 {ctx_nat} · 👥 {ctx_group} — tổng hợp từ **{n_matched}** khách hàng tương tự "
                        f"trong dữ liệu quá khứ (**{total_ratings}** lượt đánh giá)."
                    )

                    if comments_df is not None:
                        grp_reviews = comments_df[
                            (comments_df["Nationality"].astype(str).str.strip().str.lower() == ctx_nat.strip().lower())
                            & (comments_df["Group Name"].astype(str).str.strip().str.lower() == ctx_group.strip().lower())
                            & comments_df["Body"].notna()
                            & (comments_df["Body"].astype(str).str.strip() != "")
                        ].sort_values("Score_num", ascending=False).head(5)
                        if not grp_reviews.empty:
                            with st.expander(f"📜 Xem một số đánh giá tiêu biểu từ nhóm khách hàng này ({len(grp_reviews)} mẫu)"):
                                hist = grp_reviews.merge(
                                    hotel_df[["Hotel_ID", "Hotel_Name"]],
                                    left_on="Hotel ID", right_on="Hotel_ID", how="left",
                                )
                                display_cols = {"Hotel_Name": "Khách sạn", "Score_num": "Điểm"}
                                if "Score Level" in hist.columns:
                                    display_cols["Score Level"] = "Xếp loại"
                                if "Stay Details" in hist.columns:
                                    display_cols["Stay Details"] = "Chuyến đi"
                                display_cols["Review Date"] = "Ngày"
                                if "Body" in hist.columns:
                                    hist["Nhận xét"] = hist["Body"].fillna("").apply(
                                        lambda t: (t[:200] + "...") if len(t) > 200 else t
                                    )
                                hist = hist.rename(columns=display_cols)
                                show_cols = [v for v in display_cols.values() if v in hist.columns]
                                if "Nhận xét" in hist.columns:
                                    show_cols.append("Nhận xét")
                                st.dataframe(hist[show_cols], hide_index=True, use_container_width=True)

                    candidates = recommend_by_cf_uservec(
                        user_vec, user_bias, itf, hotel_idx_map, hotel_df,
                        top_n=CANDIDATE_POOL_SIZE, global_mean=model_info.get("global_mean", 0.0),
                    )
                    filtered = apply_secondary_filters(candidates, "cf1")
                    results = filtered.head(top_n)
                    st.caption(f"Sau khi lọc còn {len(filtered)} khách sạn phù hợp — hiển thị tối đa {top_n}.")
                    st.markdown(f"**Top {len(results)} khách sạn được gợi ý (điểm dự đoán):**")
                    if results.empty:
                        st.warning("Không tạo được gợi ý phù hợp với bộ lọc hiện tại.")
                    for i, (_, r) in enumerate(results.iterrows()):
                        render_hotel_card(
                            r, key_suffix=f"cf_{i}", position=i + 1,
                            match_score_pct=float(r["predicted_rating"]) * 10,
                            match_score_text=f"🔮 Điểm dự đoán: {r['predicted_rating']}/10",
                        )


# =============================================================================
# 10. TRANG: INSIGHT CHO CHỦ KHÁCH SẠN
# =============================================================================
elif page == PAGE_INSIGHT:
    render_page_banner(
        "📊 Insight dành cho chủ khách sạn",
        "Phân tích thông tin khách hàng để hiểu điểm mạnh, điểm cần cải thiện",
    )

    hotel_id = hotel_selectbox("Chọn khách sạn cần phân tích:", hotel_df, key="insight_pick")
    row = hotel_df.loc[hotel_df["Hotel_ID"] == hotel_id].iloc[0]

    st.subheader(f"🏨 {row['Hotel_Name']}")
    st.caption(f"📍 {row.get('Hotel_Address', '')}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Hạng sao", row.get("Hotel_Rank", "N/A"))
    c2.metric("Tổng điểm", f"{row['Total_Score']:.2f}/10" if pd.notna(row["Total_Score"]) else "Chưa có")
    c3.metric("Số lượt đánh giá", int(row["comments_count"]) if pd.notna(row.get("comments_count")) else "—")
    with st.expander("📄 Mô tả khách sạn"):
        st.write(row.get("Hotel_Description", "Không có mô tả."))

    # --- Tóm tắt nhanh (key highlights) — hiển thị TRƯỚC khi vào từng tab, để
    # chủ khách sạn nắm ngay vài điểm quan trọng nhất mà không cần click hết
    # 3 tab. Chỉ tính toán nhẹ (không gọi underthesea) để hiển thị tức thời.
    def _render_key_highlights():
        bits = []
        if not row[DETAIL_SCORE_COLS].isna().all():
            sys_avg_kh = hotel_df[DETAIL_SCORE_COLS].mean()
            # Làm tròn 2 chữ số TRƯỚC khi trừ, đồng bộ với logic ở tab "Điểm
            # mạnh/yếu" — chênh lệch sau làm tròn = 0 mới coi là tương đương.
            diffs = {
                c: round(row[c], 2) - round(sys_avg_kh[c], 2)
                for c in DETAIL_SCORE_COLS if pd.notna(row[c])
            }
            if diffs:
                best_c = max(diffs, key=diffs.get)
                worst_c = min(diffs, key=diffs.get)
                if diffs[best_c] > NEAR_AVG_THRESHOLD:
                    bits.append(f"💪 Điểm mạnh nhất: **{SCORE_LABELS[best_c]}** (+{diffs[best_c]:.2f} so với TB hệ thống)")
                if diffs[worst_c] < -NEAR_AVG_THRESHOLD:
                    bits.append(f"⚠️ Cần cải thiện nhất: **{SCORE_LABELS[worst_c]}** ({diffs[worst_c]:.2f} so với TB hệ thống)")
        if comments_df is not None:
            sub_kh = comments_df[comments_df["Hotel ID"] == hotel_id]
            if not sub_kh.empty:
                top_nat = sub_kh["Nationality"].value_counts()
                top_grp = sub_kh["Group Name"].value_counts()
                if not top_nat.empty and not top_grp.empty:
                    bits.append(
                        f"👥 Khách hàng chủ yếu: **{top_nat.index[0]}**, đi theo hình thức **{top_grp.index[0]}**"
                    )
        if not bits:
            return
        st.info("**🔑 Tóm tắt nhanh:**  \n" + "  \n".join(f"- {b}" for b in bits))

    _render_key_highlights()

    tabs = st.tabs(["💪 Điểm mạnh / yếu", "👥 Thống kê khách hàng", "📈 So sánh nhiều khách sạn"])

    def _safe_tab(label, fn):
        """Chạy nội dung 1 tab trong try/except, để nếu tab này lỗi thì các tab
        khác (đứng sau trong code) vẫn render bình thường — Streamlit chạy tuần
        tự hết nội dung mọi tab trong 1 lượt, nên 1 exception không bắt sẽ làm
        dừng luôn các tab phía sau."""
        try:
            fn()
        except Exception as e:
            st.error(f"⚠️ Không thể hiển thị mục này ({label}).")
            with st.expander("Chi tiết lỗi (để debug)"):
                st.exception(e)

    # --- Tab 1: Điểm mạnh / yếu ---------------------------------------------
    def _tab_strength_weakness():
        if row[DETAIL_SCORE_COLS].isna().all():
            st.info("Khách sạn này chưa có đủ dữ liệu điểm số chi tiết để phân tích.")
            return
        system_avg = hotel_df[DETAIL_SCORE_COLS].mean()
        report = pd.DataFrame({
            "Tiêu chí": [SCORE_LABELS[c] for c in DETAIL_SCORE_COLS],
            "Điểm khách sạn": [round(row[c], 2) if pd.notna(row[c]) else np.nan for c in DETAIL_SCORE_COLS],
            "Trung bình hệ thống": [round(system_avg[c], 2) for c in DETAIL_SCORE_COLS],
        })
        # Làm tròn điểm khách sạn VÀ trung bình hệ thống về 2 chữ số thập phân
        # TRƯỚC khi trừ — chỉ khi chênh lệch sau khi làm tròn đúng bằng 0 mới
        # gọi là "Tương đương trung bình" (thay vì dùng 1 ngưỡng nhỏ tuỳ ý như
        # trước). Dùng epsilon 0.005 để tránh sai số biểu diễn số thực dấu
        # phẩy động (vd. 8.10 - 8.10 có thể ra 1e-17 thay vì đúng 0).
        report["Chênh lệch"] = (report["Điểm khách sạn"] - report["Trung bình hệ thống"]).round(2)
        report["Đánh giá"] = np.select(
            [
                report["Điểm khách sạn"].isna(),
                report["Chênh lệch"].abs() < NEAR_AVG_THRESHOLD,
                report["Chênh lệch"] > 0,
            ],
            ["ℹ️ Chưa có dữ liệu", "➖ Tương đương trung bình", "✅ Điểm mạnh"],
            default="⚠️ Cần cải thiện",
        )
        report = report.sort_values(by=["Chênh lệch"], ascending=False, na_position="last")
        if pd.notna(row.get("Total_Score")):
            st.caption(
                f"📊 Tổng điểm chung của khách sạn này là **{row['Total_Score']:.2f}/10** "
                f"(xem ở phần tổng quan phía trên). Bảng dưới đây so sánh **từng tiêu chí con** "
                f"với mức trung bình toàn hệ thống — không gộp lại Tổng điểm để tránh trùng lặp."
            )
        else:
            st.caption("Khách sạn này chưa có Tổng điểm chung (chưa đủ lượt đánh giá).")

        colA, colB = st.columns([1, 1])
        with colA:
            st.plotly_chart(radar_chart(row, system_avg), use_container_width=True)
        with colB:
            def _highlight_row(r):
                if r["Đánh giá"] == "✅ Điểm mạnh":
                    return ["background-color: rgba(46, 139, 87, 0.18)"] * len(r)
                if r["Đánh giá"] == "⚠️ Cần cải thiện":
                    return ["background-color: rgba(196, 78, 82, 0.18)"] * len(r)
                if r["Đánh giá"] == "➖ Tương đương trung bình":
                    return ["background-color: rgba(158, 158, 158, 0.14)"] * len(r)
                return ["background-color: rgba(128, 128, 128, 0.10)"] * len(r)

            styled = (
                report.round(2).style.apply(_highlight_row, axis=1)
                # .round(2) chỉ làm tròn GIÁ TRỊ THẬT, không quyết định định dạng
                # HIỂN THỊ — do sai số biểu diễn số thực dấu phẩy động (vd. 8.1
                # có thể lưu là 8.099999999999999...), Styler mặc định vẫn có
                # thể hiện ra rất nhiều chữ số thập phân. Phải dùng .format()
                # tường minh để LUÔN hiển thị đúng 2 chữ số thập phân.
                .format({"Điểm khách sạn": "{:.2f}", "Trung bình hệ thống": "{:.2f}", "Chênh lệch": "{:.2f}"}, na_rep="—")
            )
            st.dataframe(styled, hide_index=True, use_container_width=True)

        # --- Từ khóa nổi bật trong nhận xét (gộp chung vào tab này) ---------
        if comments_df is not None:
            st.divider()
            st.markdown("**🔑 Từ khóa nổi bật trong nhận xét**")
            st.caption(
                "Từ khóa được trích từ review điểm cao (Tích cực, ≥8/10) và review điểm thấp hơn "
                "phần đông (Tiêu cực, <8/10) của khách sạn này — lưu ý thang điểm Agoda ở đây hiếm "
                "khi dưới 6/10, nên nhóm \"Tiêu cực\" chủ yếu là khách khen ít nhiệt tình hơn, không "
                "hẳn là chê bai nặng."
            )
            colp, coln = st.columns(2)
            with colp:
                st.markdown("**✅ Từ khóa TÍCH CỰC nổi bật**")
                pos_kw = top_keywords(comments_df, hotel_id, "positive", 15)
                if pos_kw.empty:
                    st.caption("Chưa đủ dữ liệu.")
                else:
                    st.plotly_chart(px.bar(pos_kw.sort_values("Số lần"), x="Số lần", y="Từ khóa",
                                            orientation="h", color_discrete_sequence=["#2E8B57"]),
                                     use_container_width=True)
            with coln:
                st.markdown("**⚠️ Từ khóa TIÊU CỰC nổi bật**")
                neg_kw = top_keywords(comments_df, hotel_id, "negative", 15)
                if neg_kw.empty:
                    st.caption("Chưa đủ dữ liệu.")
                else:
                    st.plotly_chart(px.bar(neg_kw.sort_values("Số lần"), x="Số lần", y="Từ khóa",
                                            orientation="h", color_discrete_sequence=["#C44E52"]),
                                     use_container_width=True)

    # --- Tab 2: Thống kê khách hàng -----------------------------------------
    def _tab_customer_stats():
        if comments_df is None:
            st.info("Chưa có dữ liệu đánh giá (`hotel_comments`) để thống kê.")
            return
        sub = comments_df[comments_df["Hotel ID"] == hotel_id]
        if sub.empty:
            st.info("Khách sạn này chưa có lượt đánh giá nào.")
            return
        cc1, cc2 = st.columns(2)
        with cc1:
            nat = sub["Nationality"].value_counts().head(8).reset_index()
            nat.columns = ["Quốc tịch", "Số lượt"]
            st.plotly_chart(px.bar(nat, x="Quốc tịch", y="Số lượt", title="Quốc tịch khách hàng"),
                             use_container_width=True)
        with cc2:
            grp = sub["Group Name"].value_counts().reset_index()
            grp.columns = ["Hình thức", "Số lượt"]
            st.plotly_chart(px.bar(grp, x="Hình thức", y="Số lượt", title="Hình thức đi du lịch"),
                             use_container_width=True)
        if "Review_Date_parsed" in sub.columns and sub["Review_Date_parsed"].notna().any():
            dated = sub.dropna(subset=["Review_Date_parsed"]).set_index("Review_Date_parsed")
            try:
                trend = dated.resample("ME").size().reset_index()  # pandas >= 2.2
            except ValueError:
                trend = dated.resample("M").size().reset_index()   # pandas < 2.2 (alias cũ)
            trend.columns = ["Tháng", "Số lượt đánh giá"]
            st.plotly_chart(px.line(trend, x="Tháng", y="Số lượt đánh giá",
                                     title="Xu hướng số lượt đánh giá theo thời gian", markers=True),
                             use_container_width=True)

    # --- Tab 3: So sánh nhiều khách sạn --------------------------------------
    def _tab_compare():
        all_pairs = build_hotel_options(hotel_df)
        label_to_id = {label: hid for label, hid in all_pairs}
        # BUG cũ: multiselect này KHÔNG có key -> Streamlit tự sinh key theo vị
        # trí/label, nên lựa chọn có thể bị mất khi widget phía trên nó (vd.
        # selectbox chọn khách sạn) khiến thứ tự render thay đổi. Gắn key rõ
        # ràng, gắn theo hotel_id đang phân tích để đổi khách sạn thì danh sách
        # so sánh cũ (không còn hợp lý) tự làm mới thay vì giữ lại nhầm lẫn.
        compare_names = persistent_multiselect(
            "Chọn thêm khách sạn khác để so sánh (tối đa 3):",
            [label for label, hid in all_pairs if hid != hotel_id],
            key=f"compare_sel_{hotel_id}",
            max_selections=3,
        )
        if not compare_names:
            st.caption("Chọn ít nhất 1 khách sạn khác để bắt đầu so sánh.")
            return

        competitor_ids = [label_to_id[n] for n in compare_names]
        ids_to_compare = [hotel_id] + competitor_ids
        comp_df = hotel_df[hotel_df["Hotel_ID"].isin(ids_to_compare)].copy()
        # Đưa khách sạn đang phân tích lên đầu, giữ nguyên thứ tự chọn cho phần còn lại
        comp_df["_order"] = comp_df["Hotel_ID"].apply(
            lambda h: -1 if h == hotel_id else ids_to_compare.index(h)
        )
        comp_df = comp_df.sort_values("_order").drop(columns="_order")

        COMPETITOR_COLORS = ["#F4A261", "#2A9D8F", "#8AB4F8"]  # cam / xanh ngọc / xanh dương nhạt

        st.caption("🏠 Khách sạn đang phân tích được tô **đậm, nét dày**; các khách sạn còn lại là đối thủ so sánh.")

        # BUG cũ: nếu 1 khách sạn thiếu điểm ở 1 vài tiêu chí con (NaN — khá phổ
        # biến, vd. Comfort_and_room_quality theo ghi chú notebook), Scatterpolar
        # nhận giá trị NaN sẽ vẽ ra hình bị hở/gãy méo rất khó nhìn mà không có
        # cảnh báo gì. Tạm điền bằng trung bình hệ thống của đúng tiêu chí đó
        # (chỉ để VẼ RADAR cho liền mạch) + ghi chú rõ, KHÔNG dùng giá trị điền
        # này ở bảng số liệu hay bảng chênh lệch bên dưới (2 bảng đó vẫn giữ NaN
        # thật để không đánh lừa chủ khách sạn).
        system_avg_cmp = hotel_df[DETAIL_SCORE_COLS].mean()
        any_missing = comp_df[DETAIL_SCORE_COLS].isna().any().any()
        if any_missing:
            st.caption(
                "ℹ️ Một vài khách sạn thiếu dữ liệu ở 1-2 tiêu chí — biểu đồ radar tạm dùng "
                "trung bình hệ thống cho phần thiếu đó để hình không bị méo (chỉ ảnh hưởng hình vẽ, "
                "không ảnh hưởng bảng số liệu/chênh lệch bên dưới)."
            )

        fig = go.Figure()
        comp_idx = 0
        for _, r in comp_df.iterrows():
            is_target = r["Hotel_ID"] == hotel_id
            r_vals = [r[c] if pd.notna(r[c]) else system_avg_cmp[c] for c in DETAIL_SCORE_COLS]
            fig.add_trace(go.Scatterpolar(
                r=r_vals, theta=[SCORE_LABELS[c] for c in DETAIL_SCORE_COLS],
                fill="toself",
                name=("🏠 " if is_target else "🆚 ") + r["Hotel_Name"],
                line=dict(
                    color="#D62728" if is_target else COMPETITOR_COLORS[comp_idx % len(COMPETITOR_COLORS)],
                    width=4 if is_target else 1.5,
                ),
                opacity=0.85 if is_target else 0.45,
            ))
            if not is_target:
                comp_idx += 1
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                           showlegend=True, height=500)
        st.plotly_chart(fig, use_container_width=True)

        # --- Bảng so sánh, có cột Vai trò + highlight dòng của mình -------------
        table = comp_df[["Hotel_Name", "Hotel_Rank"] + SCORE_COLS].rename(columns=SCORE_LABELS)
        table.insert(0, "Vai trò", comp_df["Hotel_ID"].apply(
            lambda h: "🏠 Đang phân tích" if h == hotel_id else "🆚 Đối thủ"
        ))

        def _highlight_target(r):
            if r["Vai trò"] == "🏠 Đang phân tích":
                return ["background-color: rgba(46, 139, 87, 0.18); font-weight: 600"] * len(r)
            return [""] * len(r)

        st.dataframe(
            table.style.apply(_highlight_target, axis=1)
            .format({SCORE_LABELS[c]: "{:.2f}" for c in SCORE_COLS}, na_rep="—"),
            hide_index=True, use_container_width=True,
        )

        # --- Bảng chênh lệch (gap) so với khách sạn đang phân tích --------------
        st.markdown("**📐 Chênh lệch từng tiêu chí so với khách sạn đang phân tích** "
                     "(dương/xanh = bạn đang cao hơn đối thủ, âm/đỏ = bạn đang thấp hơn đối thủ)")
        target_row = comp_df.loc[comp_df["Hotel_ID"] == hotel_id, DETAIL_SCORE_COLS].iloc[0]
        gap_rows = []
        for _, r in comp_df.loc[comp_df["Hotel_ID"] != hotel_id].iterrows():
            gap_rows.append({
                "Đối thủ": r["Hotel_Name"],
                **{SCORE_LABELS[c]: round(target_row[c] - r[c], 2)
                   if pd.notna(r[c]) and pd.notna(target_row[c]) else None
                   for c in DETAIL_SCORE_COLS}
            })
        gap_df = pd.DataFrame(gap_rows)

        def _color_gap(v):
            if pd.isna(v):
                return ""
            if v < 0:
                return "background-color: rgba(196, 78, 82, 0.18)"    # bạn thấp hơn đối thủ -> cảnh báo (đỏ)
            if v > 0:
                return "background-color: rgba(46, 139, 87, 0.18)"    # bạn cao hơn đối thủ -> tốt (xanh)
            return ""

        styled_gap = (
            gap_df.style.applymap(_color_gap, subset=[SCORE_LABELS[c] for c in DETAIL_SCORE_COLS])
            .format({SCORE_LABELS[c]: "{:.2f}" for c in DETAIL_SCORE_COLS}, na_rep="—")
        )
        st.dataframe(styled_gap, hide_index=True, use_container_width=True)

    with tabs[0]:
        _safe_tab("Điểm mạnh / yếu", _tab_strength_weakness)
    with tabs[1]:
        _safe_tab("Thống kê khách hàng", _tab_customer_stats)
    with tabs[2]:
        _safe_tab("So sánh nhiều khách sạn", _tab_compare)


# =============================================================================
# 11. TRANG: ❤️ ĐÃ LƯU
# =============================================================================
elif page == PAGE_SAVED:
    render_page_banner(
        "❤️ Khách sạn đã lưu",
        "Gom lại những khách sạn bạn thấy ưng ý từ các lượt gợi ý khác nhau để xem/so sánh sau.",
    )
    st.info(
        "💡 Danh sách này chỉ lưu trong **phiên làm việc hiện tại** (session) — sẽ mất khi bạn "
        "tải lại trang hoặc đóng trình duyệt, không lưu vĩnh viễn và không gắn với tài khoản nào."
    )

    saved_ids = st.session_state.get("saved_hotel_ids", set())
    if not saved_ids:
        st.warning(
            "Bạn chưa lưu khách sạn nào. Ở trang **Gợi ý theo Sở thích** hoặc "
            "**Gợi ý theo Khách hàng tương tự**, bấm 🤍 trên thẻ khách sạn để lưu lại."
        )
    else:
        saved_df = hotel_df[hotel_df["Hotel_ID"].isin(saved_ids)].sort_values("Hotel_Name")
        st.markdown(f"**Bạn đã lưu {len(saved_df)} khách sạn:**")
        for i, (_, row) in enumerate(saved_df.iterrows()):
            render_hotel_card(row, key_suffix=f"saved_{i}")

render_page_footer()
