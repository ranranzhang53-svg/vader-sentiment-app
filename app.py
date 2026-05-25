import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
import re
import io
import base64
import tempfile
import os

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="VADER Sentiment Analyzer",
    page_icon="🎭",
    layout="wide",
)

# ── Load VADER ───────────────────────────────────────────────
@st.cache_resource
def load_sia():
    nltk.data.path.insert(0, "C:/Users/92085/nltk_data")
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()

sia = load_sia()

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa; border: 1px solid #e9ecef;
        border-radius: 10px; padding: 16px 20px; text-align: center;
    }
    .metric-label { font-size: 13px; color: #6c757d; margin-bottom: 4px; }
    .metric-value { font-size: 28px; font-weight: 500; }
    .sentiment-badge {
        display: inline-block; padding: 4px 14px;
        border-radius: 20px; font-size: 14px; font-weight: 500;
    }
    .pos { background: #d1f5d3; color: #1a7a2e; }
    .neg { background: #fde8e8; color: #c0392b; }
    .neu { background: #e8eaf6; color: #3949ab; }
    section[data-testid="stSidebar"] { background: #fafafa; }
    .download-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ──────────────────────────────────────────────────
def classify(compound):
    if compound >= 0.05:
        return "Positive", "pos"
    elif compound <= -0.05:
        return "Negative", "neg"
    return "Neutral", "neu"

def analyze_text(text: str) -> dict:
    scores = sia.polarity_scores(text)
    label, css = classify(scores["compound"])
    return {**scores, "label": label, "css": css}

def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sentences if s.strip()]

def fig_to_html(fig: go.Figure, chart_id: str) -> str:
    # Use Plotly JSON serialization with ensure_ascii=False to preserve Unicode
    import json
    jdata = fig.to_json()
    # Ensure Chinese characters are not escaped as \uXXXX
    if isinstance(jdata, str):
        parsed = json.loads(jdata)
        jdata = json.dumps(parsed, ensure_ascii=False)
    return f'<div id="{chart_id}" class="plotly-chart"></div>\n<script>\nvar graph_{chart_id} = {jdata};\nPlotly.newPlot("{chart_id}", graph_{chart_id}.data, graph_{chart_id}.layout);\n</script>'

def build_download_page(figs_dict: dict, summary_html: str, file_prefix: str) -> str:
    charts_html = "\n".join(
        f'<div class="chart">{html}</div>' for html in figs_dict.values()
    )
    full = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Type" content="text/html; charset=utf-8">
<title>{file_prefix} - VADER Analysis</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.27.0/plotly.min.js"></script>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans SC", "Microsoft YaHei", sans-serif;
       max-width: 1100px; margin: 0 auto; padding: 24px; color: #333; }}
h1 {{ font-size: 22px; border-bottom: 2px solid #eee; padding-bottom: 8px; }}
h2 {{ font-size: 18px; margin-top: 32px; color: #555; }}
.chart {{ margin: 24px 0; border: 1px solid #eee; border-radius: 8px; padding: 12px; }}
.chart-title {{ font-size: 15px; font-weight: 500; color: #444; margin-bottom: 8px; }}
</style>
</head>
<body>
<h1>VADER Sentiment Analysis Report</h1>
<p style="color:#888; font-size:13px;">File: {file_prefix}</p>
{summary_html}
{charts_html}
</body>
</html>"""
    return full

# ── Chart builders ───────────────────────────────────────────
def make_gauge(compound: float) -> go.Figure:
    color = "#2ecc71" if compound >= 0.05 else ("#e74c3c" if compound <= -0.05 else "#5c6bc0")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=compound,
        number={"font": {"size": 36, "color": color}},
        gauge={
            "axis": {"range": [-1, 1], "tickwidth": 1, "tickcolor": "#aaa",
                     "tickvals": [-1, -0.5, 0, 0.5, 1]},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "white", "borderwidth": 0,
            "steps": [
                {"range": [-1, -0.05], "color": "#fde8e8"},
                {"range": [-0.05, 0.05], "color": "#e8eaf6"},
                {"range": [0.05, 1], "color": "#d1f5d3"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.75, "value": compound},
        },
        domain={"x": [0, 1], "y": [0, 1]},
    ))
    fig.update_layout(height=250, margin=dict(t=20, b=10, l=30, r=30),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

def make_bar(scores: dict) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Positive", "Neutral", "Negative"],
        y=[scores["pos"], scores["neu"], scores["neg"]],
        marker_color=["#2ecc71", "#5c6bc0", "#e74c3c"],
        text=[f"{v:.2f}" for v in [scores["pos"], scores["neu"], scores["neg"]]],
        textposition="outside", width=0.45,
    ))
    fig.update_layout(
        height=270, yaxis=dict(range=[0, 1.15], showgrid=True, gridcolor="#f0f0f0", tickformat=".2f"),
        xaxis=dict(showline=False), margin=dict(t=10, b=10, l=40, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
    )
    return fig

def make_timeline(df: pd.DataFrame) -> go.Figure:
    colors = df["label"].map({"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#5c6bc0"})
    fig = go.Figure(go.Bar(
        x=df.index + 1, y=df["compound"], marker_color=colors,
        text=df["label"], textposition="outside",
        customdata=df["sentence"],
        hovertemplate="<b>Sentence %{x}</b><br>%{customdata}<br>Compound: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0.05, line_dash="dot", line_color="#2ecc71", line_width=1,
                  annotation_text="+0.05 threshold")
    fig.add_hline(y=-0.05, line_dash="dot", line_color="#e74c3c", line_width=1,
                  annotation_text="-0.05 threshold")
    fig.update_layout(
        height=350, xaxis=dict(title="Sentence #", tickmode="linear"),
        yaxis=dict(title="Compound Score", range=[-1.2, 1.2],
                   zeroline=True, zerolinecolor="#ccc", gridcolor="#f0f0f0"),
        margin=dict(t=10, b=10, l=50, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
    )
    return fig

def make_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["label"].value_counts()
    labels = ["Positive", "Neutral", "Negative"]
    values = [counts.get(l, 0) for l in labels]
    colors = ["#2ecc71", "#5c6bc0", "#e74c3c"]
    fig = go.Figure(go.Pie(labels=labels, values=values, marker_colors=colors,
                           textinfo="label+percent", hole=0.4))
    fig.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10),
                      paper_bgcolor="rgba(0,0,0,0)", showlegend=True)
    return fig

def make_scatter(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=df.index + 1, y=df["compound"], mode="lines+markers",
        line=dict(color="#5c6bc0", width=2), marker=dict(size=8, color="#5c6bc0"),
        customdata=df["sentence"],
        hovertemplate="<b>Sentence %{x}</b><br>%{customdata}<br>Compound: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0.05, line_dash="dot", line_color="#2ecc71", line_width=1)
    fig.add_hline(y=-0.05, line_dash="dot", line_color="#e74c3c", line_width=1)
    fig.update_layout(
        height=300, xaxis=dict(title="Sentence #", tickmode="linear"),
        yaxis=dict(title="Compound Score", range=[-1.2, 1.2],
                   zeroline=True, zerolinecolor="#ccc", gridcolor="#f0f0f0"),
        margin=dict(t=10, b=10, l=50, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
    )
    return fig

def make_pos_neg_line(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index+1, y=df["pos"], name="Positive",
                             line=dict(color="#2ecc71", width=2), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=df.index+1, y=df["neg"], name="Negative",
                             line=dict(color="#e74c3c", width=2), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=df.index+1, y=df["neu"], name="Neutral",
                             line=dict(color="#5c6bc0", width=2, dash="dash"), mode="lines+markers"))
    fig.update_layout(
        height=300, xaxis=dict(title="Sentence #"),
        yaxis=dict(title="Score", range=[0, 1.1], gridcolor="#f0f0f0"),
        margin=dict(t=10, b=10, l=50, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig

# ── Excel builder ────────────────────────────────────────────
def build_excel(df: pd.DataFrame, summary: dict, filename_prefix: str) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        # Sheet 1: Summary
        summary_data = {
            "Metric": ["Total Sentences", "Positive", "Neutral", "Negative",
                       "Avg Compound", "Max Compound", "Min Compound"],
            "Value": [
                summary["total"], summary["pos_count"], summary["neu_count"], summary["neg_count"],
                round(summary["avg_compound"], 4),
                round(summary["max_compound"], 4),
                round(summary["min_compound"], 4),
            ],
        }
        pd.DataFrame(summary_data).to_excel(writer, sheet_name="Summary", index=False)
        ws_sum = writer.sheets["Summary"]
        ws_sum.set_column("A:A", 20)
        ws_sum.set_column("B:B", 16)

        # Sheet 2: All data
        df.to_excel(writer, sheet_name="Sentence Data", index=False)
        ws_data = writer.sheets["Sentence Data"]
        ws_data.set_column("A:A", 60)
        ws_data.set_column("B:F", 14)

        # Sheet 3: Top positive
        top_pos = df.nlargest(min(10, len(df)), "compound")[["sentence", "compound", "pos", "neg", "neu"]]
        top_pos.to_excel(writer, sheet_name="Top Positive", index=False)
        writer.sheets["Top Positive"].set_column("A:A", 60)

        # Sheet 4: Top negative
        top_neg = df.nsmallest(min(10, len(df)), "compound")[["sentence", "compound", "pos", "neg", "neu"]]
        top_neg.to_excel(writer, sheet_name="Top Negative", index=False)
        writer.sheets["Top Negative"].set_column("A:A", 60)

    buf.seek(0)
    return buf.getvalue()

# ── Summary stats ────────────────────────────────────────────
def compute_summary(df: pd.DataFrame) -> dict:
    counts = df["label"].value_counts()
    return {
        "total": len(df),
        "pos_count": int(counts.get("Positive", 0)),
        "neu_count": int(counts.get("Neutral", 0)),
        "neg_count": int(counts.get("Negative", 0)),
        "avg_compound": df["compound"].mean(),
        "max_compound": df["compound"].max(),
        "min_compound": df["compound"].min(),
    }

def render_summary_html(summary: dict) -> str:
    return f"""
    <h2>Summary Statistics</h2>
    <table style="width:100%; border-collapse:collapse; font-size:14px;">
    <tr style="background:#f0f0f0;"><td style="padding:6px 12px; font-weight:500;">Metric</td>
        <td style="padding:6px 12px; font-weight:500;">Value</td></tr>
    <tr><td style="padding:6px 12px;">Total Sentences</td><td style="padding:6px 12px;">{summary['total']}</td></tr>
    <tr style="background:#f9f9f9;"><td style="padding:6px 12px;">Positive</td>
        <td style="padding:6px 12px; color:#1a7a2e;">{summary['pos_count']}</td></tr>
    <tr><td style="padding:6px 12px;">Neutral</td>
        <td style="padding:6px 12px; color:#3949ab;">{summary['neu_count']}</td></tr>
    <tr style="background:#f9f9f9;"><td style="padding:6px 12px;">Negative</td>
        <td style="padding:6px 12px; color:#c0392b;">{summary['neg_count']}</td></tr>
    <tr><td style="padding:6px 12px;">Avg Compound</td><td style="padding:6px 12px;">{summary['avg_compound']:.4f}</td></tr>
    <tr style="background:#f9f9f9;"><td style="padding:6px 12px;">Max Compound</td>
        <td style="padding:6px 12px; color:#1a7a2e;">{summary['max_compound']:.4f}</td></tr>
    <tr><td style="padding:6px 12px;">Min Compound</td>
        <td style="padding:6px 12px; color:#c0392b;">{summary['min_compound']:.4f}</td></tr>
    </table>"""

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎭 VADER Sentiment")
    st.markdown("**VADER** (Valence Aware Dictionary and sEntiment Reasoner)")
    st.caption("Optimized for dialogues, drama scripts, and social media text.")
    st.divider()
    st.markdown("### Score guide")
    st.markdown("""
| Range | Label |
|-------|-------|
| compound >= 0.05 | Positive |
| -0.05 ~ 0.05 | Neutral |
| compound <= -0.05 | Negative |
""")
    st.divider()
    st.markdown("### Output downloads")
    st.caption("After analysis, you can download:")
    st.caption("- Excel (4 sheets)")
    st.caption("- HTML charts report")
    st.caption("- CSV raw data")
    st.caption("- JSON data")
    st.divider()
    st.caption("Built with NLTK · Streamlit · Plotly")
    st.caption("For drama script sentiment research")

# ── Main page ────────────────────────────────────────────────
st.title("🎭 VADER Sentiment Analyzer")
st.caption("Upload a text file or paste text, click analyze, get visualizations + downloads for research")

# ── File upload ──────────────────────────────────────────────
st.markdown("### Step 1: Upload your text")
col_upload, col_paste = st.columns([1, 1])
with col_upload:
    uploaded_file = st.file_uploader(
        "Upload .txt file",
        type=["txt"],
        help="Supports .txt files (drama scripts, dialogues, plain text)",
    )
with col_paste:
    paste_text = st.text_area(
        "Or paste text directly",
        height=160,
        placeholder="Paste your drama script, dialogue, or any text here...",
    )

# Determine input source
raw_text = ""
source_name = "pasted_text"
if uploaded_file is not None:
    raw_text = uploaded_file.read().decode("utf-8", errors="replace")
    source_name = uploaded_file.name.replace(".txt", "").replace(".TXT", "")
elif paste_text.strip():
    raw_text = paste_text.strip()
    source_name = "pasted_text"

# ── Analysis mode selector ───────────────────────────────────
if raw_text:
    st.markdown("### Step 2: Choose analysis mode")
    mode = st.radio(
        "How to segment text?",
        ["By sentence (recommended for scripts)", "By line (one line = one unit)", "Whole text (single score)"],
        horizontal=True,
    )
else:
    mode = "By sentence (recommended for scripts)"

# ── Analyze button ───────────────────────────────────────────
st.markdown("### Step 3: Analyze")
analyze_clicked = st.button("🔍 Start VADER Analysis", type="primary", use_container_width=True)

if analyze_clicked and not raw_text:
    st.warning("Please upload a .txt file or paste text first!")
    st.stop()

if analyze_clicked and raw_text:
    with st.spinner("Running VADER sentiment analysis..."):
        # Segment text
        if "Whole text" in mode:
            segments = [raw_text.strip()]
        elif "By line" in mode:
            segments = [l.strip() for l in raw_text.split("\n") if l.strip()]
        else:
            segments = split_sentences(raw_text)

        if not segments:
            st.warning("No text content detected.")
            st.stop()

        # Analyze each segment
        rows = []
        for i, seg in enumerate(segments):
            r = analyze_text(seg)
            rows.append({
                "sentence": seg,
                "compound": round(r["compound"], 4),
                "pos": round(r["pos"], 4),
                "neg": round(r["neg"], 4),
                "neu": round(r["neu"], 4),
                "label": r["label"],
            })
        df = pd.DataFrame(rows)
        summary = compute_summary(df)

        st.session_state["vader_df"] = df
        st.session_state["vader_summary"] = summary
        st.session_state["vader_source"] = source_name

# ── Display results ──────────────────────────────────────────
if "vader_df" in st.session_state:
    df = st.session_state["vader_df"]
    summary = st.session_state["vader_summary"]
    source_name = st.session_state.get("vader_source", "analysis")

    # ─── Summary cards ───────────────────────────────────────
    st.divider()
    st.markdown("### Results Overview")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Total Segments</div>
            <div class='metric-value'>{summary['total']}</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Positive</div>
            <div class='metric-value' style='color:#2ecc71'>{summary['pos_count']}
                <span style='font-size:13px;'>({summary['pos_count']/summary['total']*100:.0f}%)</span></div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Neutral</div>
            <div class='metric-value' style='color:#5c6bc0'>{summary['neu_count']}
                <span style='font-size:13px;'>({summary['neu_count']/summary['total']*100:.0f}%)</span></div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Negative</div>
            <div class='metric-value' style='color:#e74c3c'>{summary['neg_count']}
                <span style='font-size:13px;'>({summary['neg_count']/summary['total']*100:.0f}%)</span></div>
        </div>""", unsafe_allow_html=True)

    # ─── Charts ──────────────────────────────────────────────
    st.divider()
    st.markdown("### Visualizations")

    if len(df) == 1:
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.subheader("Overall Compound Score")
            st.plotly_chart(make_gauge(df["compound"].iloc[0]), use_container_width=True)
        with col_b:
            st.subheader("Score Breakdown")
            st.plotly_chart(make_bar(df.iloc[0]), use_container_width=True)
    else:
        # Row 1: Timeline + Distribution
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.subheader("Compound Score Timeline")
            st.plotly_chart(make_timeline(df), use_container_width=True)
        with col_b:
            st.subheader("Sentiment Distribution")
            st.plotly_chart(make_distribution(df), use_container_width=True)

        # Row 2: Trend + Pos/Neg
        col_c, col_d = st.columns([1, 1])
        with col_c:
            st.subheader("Emotion Trend")
            st.plotly_chart(make_scatter(df), use_container_width=True)
        with col_d:
            st.subheader("Pos / Neg / Neu Breakdown")
            st.plotly_chart(make_pos_neg_line(df), use_container_width=True)

    # ─── Data table ──────────────────────────────────────────
    st.divider()
    st.markdown("### Sentence Data")
    display_df = df.rename(columns={
        "sentence": "Sentence", "compound": "Compound",
        "pos": "Positive", "neg": "Negative", "neu": "Neutral", "label": "Label"
    })

    def color_label(val):
        c = {"Positive": "background-color:#d1f5d3", "Negative": "background-color:#fde8e8",
             "Neutral": "background-color:#e8eaf6"}.get(val, "")
        return c

    st.dataframe(
        display_df.style.map(color_label, subset=["Label"])
                       .bar(subset=["Compound"], color=["#f9b4b4", "#b4f9c0"], vmin=-1, vmax=1),
        use_container_width=True,
        height=min(500, 36 * len(df) + 40),
    )

    # ─── Download section ────────────────────────────────────
    st.divider()
    st.markdown("### Download Results")

    dl_col1, dl_col2 = st.columns(2)

    # 1. Excel download
    with dl_col1:
        excel_data = build_excel(df, summary, source_name)
        st.download_button(
            label="Download Excel (.xlsx) — 4 sheets",
            data=excel_data,
            file_name=f"{source_name}_vader_sentiment.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    # 2. HTML charts report
    with dl_col2:
        figs = {}
        if len(df) == 1:
            figs["gauge"] = f'<div class="chart-title">Overall Compound Score</div>' + fig_to_html(make_gauge(df["compound"].iloc[0]), "gauge")
            figs["bar"] = f'<div class="chart-title">Score Breakdown</div>' + fig_to_html(make_bar(df.iloc[0]), "bar")
        else:
            figs["timeline"] = f'<div class="chart-title">Compound Score Timeline</div>' + fig_to_html(make_timeline(df), "timeline")
            figs["dist"] = f'<div class="chart-title">Sentiment Distribution</div>' + fig_to_html(make_distribution(df), "dist")
            figs["scatter"] = f'<div class="chart-title">Emotion Trend</div>' + fig_to_html(make_scatter(df), "scatter")
            figs["posneg"] = f'<div class="chart-title">Pos / Neg / Neu Breakdown</div>' + fig_to_html(make_pos_neg_line(df), "posneg")
        summary_html = render_summary_html(summary)
        html_report = build_download_page(figs, summary_html, source_name)
        st.download_button(
            label="Download Charts Report (.html)",
            data=html_report.encode("utf-8-sig"),
            file_name=f"{source_name}_vader_charts.html",
            mime="text/html; charset=utf-8",
            use_container_width=True,
        )

    dl_col3, dl_col4 = st.columns(2)

    # 3. CSV download
    with dl_col3:
        csv_data = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Download CSV (.csv)",
            data=csv_data,
            file_name=f"{source_name}_vader_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 4. JSON download
    with dl_col4:
        json_data = df.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8")
        st.download_button(
            label="Download JSON (.json)",
            data=json_data,
            file_name=f"{source_name}_vader_data.json",
            mime="application/json",
            use_container_width=True,
        )

    st.success(f"Analysis complete! {summary['total']} segments processed. Download the files above for your research.")
