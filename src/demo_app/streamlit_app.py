"""Streamlit demo – Vietnamese Audiobook Narration Assistant.

Giao diện demo hoàn chỉnh cho hệ thống chuyển văn bản tiếng Việt thành sách nói.
Pipeline: Input (text / file / PDF) → Chuẩn hoá → TTS → Ghép audio → WAV output
"""

from __future__ import annotations

import io
import logging
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st

# ── Make src/ importable ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# ── Page config (must be the very first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="Vietnamese Audiobook Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Logging ─────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CSS – Dark premium design
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap');

/* ── Root ── */
:root {
    --bg-primary:    #0d1117;
    --bg-secondary:  #161b22;
    --bg-card:       #1c2230;
    --bg-card-hover: #232d3f;
    --accent-1:      #7c3aed;
    --accent-2:      #06b6d4;
    --accent-grad:   linear-gradient(135deg, #7c3aed 0%, #06b6d4 100%);
    --text-primary:  #e6edf3;
    --text-muted:    #8b949e;
    --border:        #30363d;
    --success:       #3fb950;
    --warning:       #d29922;
    --error:         #f85149;
    --radius-sm:     8px;
    --radius-md:     12px;
    --radius-lg:     20px;
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

.main .block-container {
    padding: 1.5rem 2rem 3rem;
    max-width: 1200px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--accent-1); border-radius: 3px; }

/* ── Hero Header ── */
.hero-header {
    background: var(--accent-grad);
    border-radius: var(--radius-lg);
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at 30% 50%, rgba(124,58,237,0.3) 0%, transparent 70%),
                radial-gradient(ellipse at 70% 50%, rgba(6,182,212,0.3) 0%, transparent 70%);
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    color: #fff !important;
    margin: 0;
    position: relative;
    letter-spacing: -0.02em;
}
.hero-sub {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.80) !important;
    margin: 0.6rem 0 0;
    position: relative;
    font-weight: 300;
}

/* ── Pipeline Badge ── */
.pipeline-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0;
    flex-wrap: wrap;
    margin: 1.5rem 0 2rem;
}
.pipe-step {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.45rem 1rem;
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--text-muted);
    transition: all 0.2s;
}
.pipe-step.active {
    background: rgba(124,58,237,0.15);
    border-color: var(--accent-1);
    color: #c4b5fd;
}
.pipe-step.done {
    background: rgba(63,185,80,0.12);
    border-color: var(--success);
    color: #7ee787;
}
.pipe-arrow {
    color: var(--text-muted);
    margin: 0 0.3rem;
    font-size: 0.9rem;
}

/* ── Cards ── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
    transition: border-color 0.2s;
}
.card:hover { border-color: var(--accent-1); }
.card-title {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ── Metric chips ── */
.metrics-row {
    display: flex;
    gap: 0.8rem;
    flex-wrap: wrap;
    margin-top: 1rem;
}
.metric-chip {
    background: rgba(124,58,237,0.12);
    border: 1px solid rgba(124,58,237,0.30);
    border-radius: 50px;
    padding: 0.35rem 0.9rem;
    font-size: 0.82rem;
    color: #c4b5fd;
    font-weight: 500;
}
.metric-chip span {
    color: var(--text-muted);
    font-weight: 400;
    margin-right: 0.2rem;
}

/* ── Normalization table ── */
.norm-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.83rem;
    margin-top: 0.5rem;
}
.norm-table th {
    background: var(--bg-secondary);
    color: var(--text-muted);
    font-weight: 600;
    text-align: left;
    padding: 0.5rem 0.8rem;
    border-bottom: 1px solid var(--border);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.norm-table td {
    padding: 0.5rem 0.8rem;
    border-bottom: 1px solid rgba(48,54,61,0.5);
    vertical-align: top;
}
.norm-table tr:hover td { background: rgba(255,255,255,0.02); }
.tag-badge {
    display: inline-block;
    background: rgba(6,182,212,0.12);
    border: 1px solid rgba(6,182,212,0.3);
    color: #67e8f9;
    border-radius: 4px;
    padding: 0.1rem 0.4rem;
    font-size: 0.72rem;
    font-family: 'Fira Code', monospace;
    margin: 1px;
}

/* ── Streamlit overrides ── */
div.stButton > button {
    background: var(--accent-grad) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.65rem 2rem !important;
    transition: opacity 0.2s, transform 0.15s !important;
    width: 100%;
}
div.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
div.stButton > button:active { transform: translateY(0) !important; }

div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'Inter', sans-serif !important;
}
div[data-testid="stTextArea"] textarea:focus,
div[data-testid="stTextInput"] input:focus {
    border-color: var(--accent-1) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.2) !important;
}

div[data-testid="stSelectbox"] > div,
div[data-testid="stSlider"] {
    background: transparent !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-secondary) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.3rem !important;
    gap: 0.2rem !important;
    border: none !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
}

div[data-testid="stFileUploader"] {
    background: var(--bg-secondary) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius-md) !important;
}
div[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-1) !important;
}

div[data-testid="stAlert"] {
    border-radius: var(--radius-sm) !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}

div[data-testid="stExpander"] {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
}

label, .stMarkdown p { color: var(--text-primary) !important; }

.stSpinner > div { border-top-color: var(--accent-1) !important; }

/* Audio player dark */
audio { filter: invert(1) hue-rotate(180deg); border-radius: 50px; width: 100%; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Lazy imports (avoid loading heavy models at startup)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_resource(show_spinner=False)
def _load_engine():
    from vietnamese_tts.engine import VietnameseTTSEngine
    return VietnameseTTSEngine()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Helper functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def extract_pdf(file_stream) -> str:
    """Trích xuất văn bản từ file PDF."""
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(file_stream)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    except ImportError:
        st.error("⚠️ Thư viện PyPDF2 chưa được cài đặt. Chạy: `pip install PyPDF2`")
        return ""
    except Exception as exc:
        LOGGER.error("PDF extraction failed: %s", exc)
        st.error(f"Không thể đọc file PDF: {exc}")
        return ""


def run_normalization_only(text: str):
    """Chỉ chạy bước chuẩn hoá văn bản, trả về records."""
    from vietnamese_audiobook_text_frontend.pipeline import build_sentence_records
    source_id = f"demo-norm-{uuid4().hex[:6]}"
    return build_sentence_records(source_id, text)


def run_full_pipeline(
    text: str,
    style: str,
    pause_config_dict: dict,
    limit_sentences: int = 0,
) -> tuple[Path, float, list, dict] | None:
    """
    Chạy toàn bộ pipeline: text → records → TTS → stitch → WAV.

    Returns (wav_path, duration_seconds, records, tts_summary) hoặc None nếu lỗi.
    """
    import json
    from vietnamese_audiobook_text_frontend.pipeline import build_sentence_records
    from vietnamese_tts.generator import AudiobookGenerator, summarize
    from audio_stitcher import stitch_audiobook, PauseConfig

    if not text.strip():
        return None

    source_id = f"demo-{uuid4().hex[:8]}"
    records = build_sentence_records(source_id, text)

    if limit_sentences > 0:
        records = records[:limit_sentences]

    if not records:
        st.error("Không tìm thấy câu hợp lệ trong văn bản.")
        return None

    workdir = Path(tempfile.mkdtemp(prefix="vn_audiobook_"))
    audio_dir = workdir / "audio" / style
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_wav = workdir / "audiobook.wav"

    # TTS
    engine = _load_engine()
    generator = AudiobookGenerator(engine=engine, style=style)
    results = generator.generate_records(records, audio_dir)
    tts_summary = summarize(results)

    # Stitch
    pause_cfg = PauseConfig(**pause_config_dict)
    stitch_result = stitch_audiobook(records, audio_dir, output_wav, pause_config=pause_cfg)

    return output_wav, stitch_result.total_duration_seconds, records, tts_summary


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  UI Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def render_pipeline_bar(active_step: int = 0, done_steps: list[int] = []):
    steps = ["📄 Input", "🔍 Chuẩn hoá", "🔊 TTS", "✂️ Ghép audio", "💾 Output"]
    parts = []
    for i, s in enumerate(steps):
        css = "pipe-step"
        if i in done_steps:
            css += " done"
        elif i == active_step:
            css += " active"
        parts.append(f'<span class="{css}">{s}</span>')
        if i < len(steps) - 1:
            parts.append('<span class="pipe-arrow">›</span>')
    st.markdown(
        f'<div class="pipeline-bar">{"".join(parts)}</div>',
        unsafe_allow_html=True,
    )


def render_norm_table(records, max_rows: int = 20):
    """Hiển thị bảng chuẩn hoá câu."""
    rows_html = ""
    for r in records[:max_rows]:
        actions = "".join(
            f'<span class="tag-badge">{a}</span>'
            for a in (r.normalization_actions or [])
        ) or '<span style="color:var(--text-muted)">—</span>'
        rows_html += f"""
        <tr>
            <td>{r.paragraph_id}.{r.sentence_id}</td>
            <td>{r.raw_text}</td>
            <td style="font-family:\'Fira Code\',monospace;font-size:0.80rem">{r.normalized_text}</td>
            <td>{actions}</td>
        </tr>"""

    st.markdown(
        f"""
        <table class="norm-table">
            <thead>
                <tr>
                    <th>#</th>
                    <th>Văn bản gốc</th>
                    <th>Sau chuẩn hoá</th>
                    <th>Hành động</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
    if len(records) > max_rows:
        st.caption(f"Hiển thị {max_rows}/{len(records)} câu.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Sidebar
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def sidebar_settings() -> dict:
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center;margin-bottom:1.5rem">
                <div style="font-size:2.5rem">🎙️</div>
                <div style="font-weight:700;font-size:1.1rem;color:#e6edf3">VN Audiobook</div>
                <div style="font-size:0.78rem;color:#8b949e">Narration Assistant</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("#### 🎭 Phong cách đọc")
        style = st.selectbox(
            "Tốc độ giọng đọc",
            options=["normal", "slow", "fast"],
            index=0,
            format_func=lambda x: {"normal": "⚖️ Bình thường", "slow": "🐢 Chậm", "fast": "⚡ Nhanh"}[x],
            help="Điều chỉnh tốc độ đọc của model TTS VITS.",
            key="style_select",
        )

        st.markdown("---")
        st.markdown("#### ⏸️ Cài đặt khoảng lặng")
        with st.expander("Tuỳ chỉnh pause (giây)", expanded=False):
            pause_default  = st.slider("Giữa câu",         0.0, 1.0, 0.08, 0.01, key="p_default")
            pause_comma    = st.slider("Sau dấu phẩy",     0.0, 1.0, 0.18, 0.01, key="p_comma")
            pause_period   = st.slider("Sau dấu chấm / ? !", 0.0, 1.0, 0.22, 0.01, key="p_period")
            pause_semicolon= st.slider("Sau ; :",           0.0, 1.0, 0.18, 0.01, key="p_semi")
            pause_paragraph= st.slider("Giữa đoạn",        0.0, 2.0, 0.45, 0.05, key="p_para")
            pause_dialogue = st.slider("Sau hội thoại",    0.0, 1.0, 0.25, 0.01, key="p_dial")
            pause_title    = st.slider("Sau tiêu đề",      0.0, 2.0, 0.40, 0.05, key="p_title")

        st.markdown("---")
        st.markdown("#### 🔬 Tùy chọn nâng cao")
        limit = st.number_input(
            "Giới hạn số câu (0 = tất cả)",
            min_value=0, max_value=500, value=0, step=5,
            help="Nhập số câu muốn tổng hợp (hữu ích để thử nghiệm nhanh).",
            key="limit_input",
        )

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:0.75rem;color:#8b949e;text-align:center;line-height:1.6">
                <b>Pipeline:</b> Text Frontend → MMS-TTS-VIE → Audio Stitcher<br>
                Model: <code>facebook/mms-tts-vie</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "style": style,
        "limit": int(limit),
        "pause_config": {
            "pause_default":   pause_default,
            "pause_comma":     pause_comma,
            "pause_period":    pause_period,
            "pause_semicolon": pause_semicolon,
            "pause_paragraph": pause_paragraph,
            "pause_dialogue":  pause_dialogue,
            "pause_title":     pause_title,
        },
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main() -> None:
    settings = sidebar_settings()

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="hero-header">
            <h1 class="hero-title">🎙️ Vietnamese Audiobook Assistant</h1>
            <p class="hero-sub">
                Chuyển văn bản tiếng Việt thành sách nói chất lượng cao<br>
                Text Frontend · VITS TTS · Audio Stitcher
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Pipeline indicator ────────────────────────────────────────────────────
    render_pipeline_bar(active_step=0)

    # ── Input tabs ────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="card-title">📥 NGUỒN VĂN BẢN</div>',
        unsafe_allow_html=True,
    )

    tab_text, tab_file, tab_pdf = st.tabs(
        ["✏️  Nhập trực tiếp", "📄  File TXT", "📑  File PDF"]
    )

    input_text = ""

    with tab_text:
        st.markdown("")
        input_text_area = st.text_area(
            "Nhập văn bản tiếng Việt",
            value="Xin chào! Đây là hệ thống chuyển văn bản tiếng Việt thành sách nói. "
                  "Chương 1: Giới thiệu. Hệ thống sử dụng model MMS-TTS của Meta và pipeline "
                  "chuẩn hoá văn bản chuyên biệt cho tiếng Việt.",
            height=220,
            placeholder="Nhập hoặc dán văn bản tiếng Việt vào đây...",
            key="text_input_area",
            label_visibility="collapsed",
        )
        if st.session_state.get("active_tab") != "text":
            st.session_state["active_tab"] = "text"
        input_text = input_text_area

    with tab_file:
        st.markdown("")
        uploaded_txt = st.file_uploader(
            "Tải lên file TXT",
            type=["txt"],
            key="file_uploader_txt",
            label_visibility="collapsed",
        )
        if uploaded_txt:
            raw = uploaded_txt.read()
            # Try UTF-8 then fallback
            try:
                file_text = raw.decode("utf-8")
            except UnicodeDecodeError:
                file_text = raw.decode("utf-8-sig", errors="replace")

            st.session_state["active_tab"] = "file"
            st.markdown(
                f'<div class="card-title">👁️ XEM TRƯỚC — {uploaded_txt.name}</div>',
                unsafe_allow_html=True,
            )
            preview = st.text_area(
                "Nội dung file",
                value=file_text,
                height=200,
                key="file_preview_area",
                label_visibility="collapsed",
            )
            input_text = preview
        else:
            st.info("Kéo thả hoặc chọn file `.txt` để tải lên.", icon="📎")

    with tab_pdf:
        st.markdown("")
        uploaded_pdf = st.file_uploader(
            "Tải lên file PDF",
            type=["pdf"],
            key="file_uploader_pdf",
            label_visibility="collapsed",
        )
        if uploaded_pdf:
            with st.spinner("Đang trích xuất văn bản từ PDF..."):
                pdf_text = extract_pdf(uploaded_pdf)

            st.session_state["active_tab"] = "pdf"
            if pdf_text:
                st.success(f"Đã trích xuất **{len(pdf_text.split())} từ** từ **{uploaded_pdf.name}**.")
                preview_pdf = st.text_area(
                    "Nội dung trích xuất",
                    value=pdf_text,
                    height=200,
                    key="pdf_preview_area",
                    label_visibility="collapsed",
                )
                input_text = preview_pdf
            else:
                st.error("Không trích xuất được văn bản từ PDF này.")
        else:
            st.info("Kéo thả hoặc chọn file `.pdf` để tải lên.", icon="📎")

    # ── Normalisation Preview ─────────────────────────────────────────────────
    st.markdown("")
    with st.expander("🔍 Xem trước bước chuẩn hoá văn bản", expanded=False):
        if st.button("▶ Phân tích văn bản", key="btn_norm_only"):
            if not input_text.strip():
                st.warning("Chưa có văn bản để phân tích.")
            else:
                render_pipeline_bar(active_step=1)
                with st.spinner("Đang phân tích..."):
                    try:
                        records = run_normalization_only(input_text)
                        st.session_state["norm_records"] = records
                    except Exception as exc:
                        st.error(f"Lỗi khi chuẩn hoá: {exc}")

        if "norm_records" in st.session_state:
            records = st.session_state["norm_records"]
            # Quick stats
            n_par = max((r.paragraph_id for r in records), default=0)
            n_sent = len(records)
            n_titles = sum(1 for r in records if r.is_title)
            n_dialogues = sum(1 for r in records if r.is_dialogue)
            actions_all: set[str] = set()
            for r in records:
                actions_all.update(r.normalization_actions or [])

            st.markdown(
                f"""
                <div class="metrics-row">
                    <div class="metric-chip"><span>Đoạn văn</span>{n_par}</div>
                    <div class="metric-chip"><span>Câu</span>{n_sent}</div>
                    <div class="metric-chip"><span>Tiêu đề</span>{n_titles}</div>
                    <div class="metric-chip"><span>Hội thoại</span>{n_dialogues}</div>
                    <div class="metric-chip"><span>Chuẩn hoá</span>{len(actions_all)} loại</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("")
            render_norm_table(records, max_rows=25)

    # ── Generate button ───────────────────────────────────────────────────────
    st.markdown("")
    col_btn, col_info = st.columns([2, 3])
    with col_btn:
        do_generate = st.button(
            "🎙️ Tạo file âm thanh",
            key="btn_generate",
            use_container_width=True,
        )
    with col_info:
        style_label = {"normal": "⚖️ Bình thường", "slow": "🐢 Chậm", "fast": "⚡ Nhanh"}
        st.markdown(
            f"""
            <div style="padding:0.65rem 1rem;background:var(--bg-card);border-radius:8px;
                        border:1px solid var(--border);font-size:0.85rem;color:var(--text-muted)">
                🎭 Phong cách: <b style="color:#c4b5fd">{style_label[settings['style']]}</b> &nbsp;·&nbsp;
                📊 Model: <b style="color:#67e8f9">facebook/mms-tts-vie</b>
                {"&nbsp;·&nbsp; ✂️ Giới hạn: <b>" + str(settings['limit']) + " câu</b>" if settings['limit'] > 0 else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Pipeline execution ────────────────────────────────────────────────────
    if do_generate:
        if not input_text.strip():
            st.warning("⚠️ Vui lòng nhập hoặc tải lên văn bản trước khi tạo âm thanh.")
            st.stop()

        # Progress display
        render_pipeline_bar(active_step=1)
        progress_ph = st.empty()
        status_ph   = st.empty()

        with progress_ph.container():
            prog_bar = st.progress(0, text="Đang chuẩn bị...")

        t_start = time.perf_counter()

        try:
            # Step 1: Normalisation (fast)
            status_ph.info("🔍 **Bước 1/3** — Chuẩn hoá văn bản...")
            prog_bar.progress(10, text="Chuẩn hoá văn bản...")

            # Step 2: TTS + Stitch (slow)
            status_ph.info("🔊 **Bước 2/3** — Tổng hợp giọng nói (có thể mất vài phút)...")
            prog_bar.progress(25, text="Đang tải model TTS...")

            result = run_full_pipeline(
                text=input_text,
                style=settings["style"],
                pause_config_dict=settings["pause_config"],
                limit_sentences=settings["limit"],
            )

            prog_bar.progress(90, text="Đang ghép audio...")
            status_ph.info("✂️ **Bước 3/3** — Ghép audio...")
            time.sleep(0.3)
            prog_bar.progress(100, text="Hoàn thành!")

        except Exception as exc:
            progress_ph.empty()
            status_ph.empty()
            st.error(f"❌ Lỗi khi tổng hợp: {exc}")
            LOGGER.exception("Pipeline error")
            st.stop()

        elapsed = time.perf_counter() - t_start

        progress_ph.empty()
        status_ph.empty()

        if result is None:
            st.error("Pipeline không trả về kết quả.")
            st.stop()

        wav_path, duration, records, tts_summary = result

        # ── Pipeline done indicator ───────────────────────────────────────────
        render_pipeline_bar(active_step=4, done_steps=[0, 1, 2, 3, 4])

        # ── Success banner ────────────────────────────────────────────────────
        st.success(
            f"✅ Tổng hợp hoàn thành! · "
            f"**{len(records)} câu** · "
            f"Thời lượng audio: **{duration:.1f}s** · "
            f"Thời gian xử lý: **{elapsed:.1f}s**"
        )

        # ── Output section ────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown(
            '<div class="card-title">🎧 KẾT QUẢ ÂM THANH</div>',
            unsafe_allow_html=True,
        )

        wav_bytes = wav_path.read_bytes()

        col_player, col_download = st.columns([3, 1])
        with col_player:
            st.audio(wav_bytes, format="audio/wav")
        with col_download:
            fname = f"audiobook_{settings['style']}_{uuid4().hex[:6]}.wav"
            st.download_button(
                label="⬇️ Tải WAV",
                data=wav_bytes,
                file_name=fname,
                mime="audio/wav",
                use_container_width=True,
                key="btn_download_wav",
            )

        # ── Metrics ───────────────────────────────────────────────────────────
        n_par = max((r.paragraph_id for r in records), default=0)
        clipped = tts_summary.get("clipped_sentences", 0)
        silent  = tts_summary.get("silent_sentences", 0)
        rtf     = tts_summary.get("overall_real_time_factor", 0)

        st.markdown(
            f"""
            <div class="metrics-row" style="margin-top:1rem">
                <div class="metric-chip"><span>Câu</span>{len(records)}</div>
                <div class="metric-chip"><span>Đoạn</span>{n_par}</div>
                <div class="metric-chip"><span>Thời lượng</span>{duration:.1f}s</div>
                <div class="metric-chip"><span>RTF</span>{rtf:.2f}</div>
                <div class="metric-chip"><span>Xử lý</span>{elapsed:.1f}s</div>
                {"<div class='metric-chip' style='border-color:#f85149;color:#f85149'><span>Clipped</span>" + str(clipped) + "</div>" if clipped else ""}
                {"<div class='metric-chip' style='border-color:#d29922;color:#d29922'><span>Silent</span>" + str(silent) + "</div>" if silent else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Normalisation table ───────────────────────────────────────────────
        st.markdown("")
        with st.expander("📋 Chi tiết chuẩn hoá câu", expanded=False):
            render_norm_table(records, max_rows=30)

        # ── TTS summary JSON ──────────────────────────────────────────────────
        with st.expander("📊 Tóm tắt TTS (JSON)", expanded=False):
            st.json(tts_summary)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    main()
