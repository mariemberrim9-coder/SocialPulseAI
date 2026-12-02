"""SocialPulse · Command Center — design « Command Center » branché sur les vraies données.

Lancer depuis la racine du projet :
    streamlit run dashboard/app_command_center.py

Utilise data_loader.py (comments.csv + topics) : colonnes attendues
assistant, sentiment, topic, text  (+ optionnelles : date, confidence, source).
"""
from __future__ import annotations

import sys
import textwrap
from datetime import datetime
from html import escape as esc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_loader as dl

# Lancement direct possible avec « python app_command_center.py »
if __name__ == "__main__":
    from streamlit import runtime

    if not runtime.exists():
        import subprocess

        sys.exit(subprocess.call([
            sys.executable, "-m", "streamlit", "run", __file__,
            "--theme.base", "dark", "--theme.primaryColor", "#22D3EE",
            "--theme.backgroundColor", "#060912", "--theme.secondaryBackgroundColor", "#0B1220",
            "--theme.textColor", "#E2E8F0", "--client.toolbarMode", "viewer",
        ]))

st.set_page_config(page_title="SocialPulse · Command Center", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

# ==========================================================================
# 1. Design system
# ==========================================================================
C = {"bg": "#060912", "cyan": "#22D3EE", "lime": "#A3E635", "coral": "#FB7185", "amber": "#FBBF24",
     "slate": "#94A3B8"}
SENT_COLORS = {"positive": "#34D399", "negative": "#FB7185", "neutral": "#94A3B8"}
SENT_LABEL = {"positive": "Positif", "negative": "Négatif", "neutral": "Neutre"}
SENT_EMOJI = {"positive": "😀", "negative": "😠", "neutral": "😐"}
BRAND = {"chatgpt": "#34D399", "gemini": "#818CF8", "claude": "#FB923C"}
FALLBACK = ["#F472B6", "#22D3EE", "#FBBF24", "#A3E635"]
RANGE_LABEL = {7: "7 derniers jours", 30: "30 derniers jours", 90: "90 derniers jours", 0: "Toute la période"}
FREQ_LABEL = {"D": "jour", "W": "semaine", "MS": "mois"}
PLOTLY_CONFIG = {"displayModeBar": False}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
:root { --bg:#060912; --surface:rgba(255,255,255,0.035); --border:rgba(255,255,255,0.08);
  --text:#E2E8F0; --muted:#8391A7; --cyan:#22D3EE; --lime:#A3E635; --coral:#FB7185; --amber:#FBBF24;
  --grad: linear-gradient(120deg, var(--cyan) 0%, var(--lime) 100%); }
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
  font-family:'Space Grotesk', system-ui, sans-serif !important; }
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(34,211,238,0.14), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(163,230,53,0.10), transparent 60%),
    radial-gradient(800px 600px at 50% 120%, rgba(251,113,133,0.08), transparent 60%), var(--bg);
  color: var(--text); }
.stApp::before { content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background-image: linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
  background-size:48px 48px; mask-image: radial-gradient(ellipse at 50% 0%, black 30%, transparent 75%); }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stDecoration"] { visibility:hidden; height:0; }
.block-container { padding-top:2rem; padding-bottom:4rem; max-width:1440px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, rgba(10,15,28,0.95), rgba(6,9,18,0.98));
  border-right:1px solid var(--border); }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p { color: var(--muted) !important; }
.brand { display:flex; align-items:center; gap:.7rem; margin:.2rem 0 1.6rem; }
.brand-logo { width:42px; height:42px; border-radius:12px; display:grid; place-items:center; background:var(--grad);
  color:#061018; font-weight:700; font-size:1.3rem; box-shadow:0 0 24px rgba(34,211,238,.45); }
.brand-name { font-weight:700; font-size:1.15rem; color:var(--text); letter-spacing:-.01em; }
.brand-sub { font-size:.7rem; color:var(--muted); letter-spacing:.18em; text-transform:uppercase; }
.side-title { font-size:.68rem; letter-spacing:.2em; text-transform:uppercase; color:var(--muted);
  margin:1.4rem 0 .4rem; font-family:'JetBrains Mono', monospace; }
.side-card { margin-top:1.6rem; padding:1rem; border-radius:16px; border:1px solid var(--border);
  background: linear-gradient(135deg, rgba(34,211,238,.08), rgba(163,230,53,.05)); font-size:.82rem; color:var(--muted); }
.side-card b { color: var(--text); }

/* Cartes */
[class*="st-key-card"] { background:var(--surface); border:1px solid var(--border); border-radius:22px;
  padding:1.25rem 1.35rem 1rem; backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  box-shadow:0 1px 0 rgba(255,255,255,0.04) inset, 0 20px 50px -30px rgba(0,0,0,.8);
  transition:border-color .25s ease, transform .25s ease; }
[class*="st-key-card"]:hover { border-color: rgba(34,211,238,0.28); }
.card-head { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; margin-bottom:.4rem; }
.card-title { font-size:1.02rem; font-weight:600; color:var(--text); display:flex; align-items:center; gap:.55rem; }
.card-title .ico { width:30px; height:30px; border-radius:9px; display:grid; place-items:center;
  background:rgba(34,211,238,.1); border:1px solid rgba(34,211,238,.25); font-size:.9rem; }
.card-sub { font-size:.8rem; color:var(--muted); margin-top:.15rem; }
.badge { font-family:'JetBrains Mono', monospace; font-size:.62rem; letter-spacing:.14em; text-transform:uppercase;
  padding:.3rem .6rem; border-radius:999px; border:1px solid rgba(163,230,53,.35); color:var(--lime);
  background:rgba(163,230,53,.08); white-space:nowrap; }

/* Hero */
.hero { position:relative; padding:.4rem 0 1.6rem; z-index:1; }
.eyebrow { display:inline-flex; align-items:center; gap:.55rem; font-family:'JetBrains Mono', monospace; font-size:.7rem;
  letter-spacing:.2em; text-transform:uppercase; color:var(--muted); padding:.35rem .8rem;
  border:1px solid var(--border); border-radius:999px; background:rgba(255,255,255,.02); }
.live-dot { width:8px; height:8px; border-radius:50%; background:var(--lime); box-shadow:0 0 0 0 rgba(163,230,53,.7);
  animation:pulse 1.8s infinite; }
@keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(163,230,53,.6); } 70% { box-shadow:0 0 0 10px rgba(163,230,53,0); }
  100% { box-shadow:0 0 0 0 rgba(163,230,53,0); } }
.hero h1 { font-size:clamp(2.2rem,4vw,3.4rem); font-weight:700; letter-spacing:-.035em; line-height:1.05;
  margin:.9rem 0 .5rem; color:var(--text); padding:0; }
.hero h1 .grad { background:linear-gradient(100deg, var(--cyan), var(--lime), var(--cyan)); background-size:200% auto;
  -webkit-background-clip:text; background-clip:text; color:transparent; animation:shine 6s linear infinite; }
@keyframes shine { to { background-position:200% center; } }
.hero p { color:var(--muted); font-size:1.02rem; max-width:640px; margin:0; }

/* KPI */
.kpi { position:relative; overflow:hidden; border-radius:22px; padding:1.2rem 1.3rem 1rem; background:var(--surface);
  border:1px solid var(--border); backdrop-filter:blur(14px); animation:rise .6s ease both; height:100%; }
.kpi::after { content:""; position:absolute; inset:auto -40% -60% auto; width:180px; height:180px; border-radius:50%;
  background:var(--glow); filter:blur(60px); opacity:.35; }
.kpi-top { display:flex; justify-content:space-between; align-items:center; }
.kpi-label { font-size:.78rem; color:var(--muted); letter-spacing:.02em; }
.kpi-ico { font-size:1.25rem; }
.kpi-value { font-size:2.1rem; font-weight:700; letter-spacing:-.03em; margin:.35rem 0 .2rem; color:var(--text); }
.kpi-foot { display:flex; justify-content:space-between; align-items:flex-end; gap:.5rem; }
.pill { font-family:'JetBrains Mono', monospace; font-size:.72rem; font-weight:600; padding:.22rem .55rem; border-radius:999px; }
.pill.up { color:#34D399; background:rgba(52,211,153,.12); }
.pill.down { color:#FB7185; background:rgba(251,113,133,.12); }
.pill.flat { color:#94A3B8; background:rgba(148,163,184,.12); }
.kpi-cmp { font-size:.7rem; color:var(--muted); margin-left:.4rem; }
@keyframes rise { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:none; } }

/* Insights + duel */
.insights { display:grid; grid-template-columns:repeat(auto-fit, minmax(230px, 1fr)); gap:.85rem; margin-top:.6rem; }
.insight { position:relative; padding:1rem 1.05rem; border-radius:16px; background:rgba(255,255,255,.025);
  border:1px solid var(--border); animation:rise .6s ease both; }
.insight::before { content:""; position:absolute; left:0; top:14px; bottom:14px; width:3px; border-radius:3px; background:var(--accent); }
.insight-tag { font-family:'JetBrains Mono', monospace; font-size:.62rem; letter-spacing:.16em; text-transform:uppercase; color:var(--accent); }
.insight-text { font-size:.9rem; color:var(--text); margin-top:.35rem; line-height:1.45; }
.insight-text b { color:var(--accent); font-weight:600; }
.sbar { display:flex; height:8px; border-radius:99px; overflow:hidden; margin-top:.7rem; background:rgba(255,255,255,.06); }
.sbar span { display:block; height:100%; }

/* Flux */
.feed { display:flex; flex-direction:column; gap:.6rem; margin-top:.4rem; }
.post { display:grid; grid-template-columns:40px 1fr auto; gap:.85rem; align-items:center; padding:.75rem .9rem;
  border-radius:14px; background:rgba(255,255,255,.02); border:1px solid var(--border); transition:background .2s; }
.post:hover { background: rgba(34,211,238,.05); }
.post-av { width:40px; height:40px; border-radius:12px; display:grid; place-items:center; font-weight:700; color:#061018; font-size:.9rem; }
.post-meta { font-size:.7rem; color:var(--muted); font-family:'JetBrains Mono', monospace; }
.post-text { font-size:.88rem; color:var(--text); margin-top:.15rem; }
.post-right { display:flex; flex-direction:column; align-items:flex-end; gap:.35rem; min-width:120px; }
.chip { font-size:.7rem; font-weight:600; padding:.18rem .55rem; border-radius:999px; }
.conf { width:110px; height:5px; border-radius:5px; background:rgba(255,255,255,.07); overflow:hidden; }
.conf > span { display:block; height:100%; border-radius:5px; background:var(--grad); }
.conf-lbl { font-size:.66rem; color:var(--muted); font-family:'JetBrains Mono', monospace; }

/* Widgets */
.stDownloadButton button, .stButton button { background:var(--grad) !important; color:#061018 !important; border:none !important;
  font-weight:700 !important; border-radius:14px !important; padding:.65rem 1.2rem !important;
  box-shadow:0 10px 30px -10px rgba(34,211,238,.6) !important; transition:transform .2s ease, box-shadow .2s ease !important; }
.stDownloadButton button:hover, .stButton button:hover { transform:translateY(-2px); box-shadow:0 16px 40px -12px rgba(163,230,53,.7) !important; }
[data-testid="stTabs"] [role="tablist"] { gap:.4rem; background:rgba(255,255,255,.03); padding:.3rem; border-radius:14px;
  border:1px solid var(--border) !important; width:fit-content; box-shadow:none !important; }
[data-testid="stTab"] { border-radius:10px; padding:.35rem 1rem; color:var(--muted) !important; }
[data-testid="stTab"] p { color:inherit !important; }
[data-testid="stTab"][aria-selected="true"] { background:rgba(34,211,238,.12) !important; color:var(--text) !important; }
[data-testid="stTabs"] .react-aria-SelectionIndicator { display:none !important; }
.tbl-wrap { max-height:420px; overflow:auto; border-radius:14px; border:1px solid var(--border); margin-top:.6rem; }
.tbl { width:100%; border-collapse:collapse; font-size:.84rem; border:none !important; margin:0 !important; }
.tbl th, .tbl td { border-left:none !important; border-right:none !important; border-top:none !important; }
.tbl th { position:sticky; top:0; background:#0B1220; color:var(--muted); font-weight:500; text-align:left; font-size:.7rem;
  letter-spacing:.12em; text-transform:uppercase; padding:.7rem .8rem; border-bottom:1px solid var(--border); }
.tbl td { padding:.6rem .8rem; border-bottom:1px solid rgba(255,255,255,.04); color:var(--text); white-space:nowrap; }
.tbl td.txt { white-space:normal; min-width:280px; }
.tbl td.mono { font-family:'JetBrains Mono', monospace; color:var(--muted); font-size:.75rem; }
.tbl tr:hover td { background:rgba(34,211,238,.04); }
.tbl .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.45rem; }
.tbl .conf { width:80px; display:inline-block; vertical-align:middle; margin-right:.4rem; }
[data-testid="stDataFrame"] { border-radius:14px; overflow:hidden; border:1px solid var(--border); }
[data-testid="stToolbar"], [data-testid="stAppDeployButton"] { display:none !important; }
.stSelectbox [data-rac][role="group"], .stMultiSelect [data-rac][role="group"] {
  background:rgba(255,255,255,.04) !important; border:1px solid var(--border) !important; border-radius:12px !important; }
.stSelectbox input, .stMultiSelect input, .stNumberInput input { color:var(--text) !important; background:transparent !important; }
.stSelectbox button, .stMultiSelect button { color:var(--muted) !important; }
.stMultiSelect [data-tag] { background:rgba(34,211,238,.12) !important; border:1px solid rgba(34,211,238,.3) !important;
  color:var(--cyan) !important; border-radius:8px !important; }
.stMultiSelect [data-tag] * { color:var(--cyan) !important; }
section[data-testid="stSidebar"] .stMultiSelect [data-rac][role="group"] { max-height:150px; overflow-y:auto; }
[role="listbox"], .react-aria-Popover { background:#0B1220 !important; border-color:var(--border) !important; color:var(--text) !important; }
[role="option"] { color:var(--text) !important; }
[role="option"][data-focused], [role="option"][data-hovered], [role="option"]:hover { background:rgba(34,211,238,.12) !important; }
[data-testid="stButtonGroup"] button, [data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-pills"],
[data-testid="stBaseButton-segmented_controlActive"], [data-testid="stBaseButton-pillsActive"] {
  background:rgba(255,255,255,.03) !important; color:var(--muted) !important; border:1px solid var(--border) !important; }
[data-testid="stBaseButton-segmented_controlActive"], [data-testid="stBaseButton-pillsActive"] {
  background:rgba(34,211,238,.14) !important; color:var(--text) !important; border-color:rgba(34,211,238,.45) !important;
  box-shadow:0 0 18px -6px rgba(34,211,238,.6); }
[data-testid="stBaseButton-segmented_controlActive"] p, [data-testid="stBaseButton-pillsActive"] p { color:var(--text) !important; }
[data-testid="stAlert"] { background:rgba(34,211,238,.06) !important; color:var(--text) !important; border-radius:14px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(markup: str) -> None:
    """Affiche du HTML sans que l'indentation soit interprétée comme du code Markdown."""
    clean = "\n".join(line.strip() for line in textwrap.dedent(markup).splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def safe(text: object, limit: int | None = None) -> str:
    """Texte utilisateur → HTML sûr (échappé, une seule ligne, '$' neutralisé pour le rendu Markdown)."""
    t = " ".join(str(text).split())
    if limit and len(t) > limit:
        t = t[: limit - 1].rstrip() + "…"
    return esc(t).replace("$", "&#36;")


def card_head(icon: str, title: str, subtitle: str, badge: str | None = None) -> None:
    badge_html = f'<span class="badge">{badge}</span>' if badge else ""
    html(f"""
    <div class="card-head"><div>
      <div class="card-title"><span class="ico">{icon}</span>{title}</div>
      <div class="card-sub">{subtitle}</div></div>{badge_html}</div>
    """)


def style_fig(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Space Grotesk, sans-serif", color="#A8B3C7", size=12), margin=dict(l=4, r=4, t=10, b=4),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0B1220", bordercolor=C["cyan"], font=dict(family="Space Grotesk", color="#E2E8F0")),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,0.06)", title=None)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.08)", zeroline=False, title=None)
    return fig


def fmt_int(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


def kind_of(s: object) -> str:
    s = str(s).lower()
    return "positive" if s.startswith("pos") else "negative" if s.startswith("neg") else "neutral"


def acolor(name: str, order: list[str]) -> str:
    low = str(name).lower()
    for k, v in BRAND.items():
        if k in low:
            return v
    return FALLBACK[(order.index(name) if name in order else 0) % len(FALLBACK)]


# ==========================================================================
# 2. Données réelles (data_loader)
# ==========================================================================
@st.cache_data(show_spinner=False)
def load(signature: tuple):
    df, warnings = dl.load_comments(dl.DATA_DIR / dl.COMMENTS_FILE)
    return df, warnings, dl.load_topic_keywords(dl.DATA_DIR / dl.TOPICS_FILE)


try:
    df_all, warnings, keywords = load(dl.file_signature())
except dl.DataError as e:
    st.title("SocialPulse")
    st.error(str(e))
    st.info(f"Mets `{dl.COMMENTS_FILE}` dans `{dl.DATA_DIR}` puis recharge la page.")
    st.stop()

df_all = df_all.copy()
df_all["sent"] = df_all["sentiment"].map(kind_of)
df_all["text"] = df_all["text"].fillna("").astype(str)
has_date = "date" in df_all and df_all["date"].notna().any()
has_conf = "confidence" in df_all
has_src = "source" in df_all


def split_sentiment(d: pd.DataFrame) -> dict:
    s = d["sent"].value_counts(normalize=True)
    return {k: float(s.get(k, 0)) for k in ("positive", "negative", "neutral")}


def pulse_of(s: dict) -> float:  # 50 = équilibre, 100 = 100 % positif
    return (s["positive"] - s["negative"] + 1) / 2 * 100


def get_kpis(d: pd.DataFrame) -> dict:
    span = (d["date"].max() - d["date"].min()).days if has_date and d["date"].notna().any() else 0
    if span >= 2:
        cutoff = d["date"].max() - pd.Timedelta(days=span / 2)
        cur, prev = d[d["date"] >= cutoff], d[d["date"] < cutoff]
    else:
        cur, prev = d, d.iloc[0:0]
    s_all, s_cur = split_sentiment(d), split_sentiment(cur)
    if prev.empty:
        return {"total": len(d), "total_delta": 0.0, "split": s_all, "split_delta": {k: 0.0 for k in s_all},
                "pulse": pulse_of(s_all), "pulse_delta": 0.0, "span": span}
    s_prev = split_sentiment(prev)
    return {"total": len(d), "total_delta": (len(cur) - len(prev)) / max(len(prev), 1), "split": s_all,
            "split_delta": {k: s_cur[k] - s_prev[k] for k in s_cur},
            "pulse": pulse_of(s_all), "pulse_delta": pulse_of(s_cur) - pulse_of(s_prev), "span": span}


def get_topics(d: pd.DataFrame) -> pd.DataFrame:
    scored = d.assign(s=d["sent"].map({"positive": 1, "neutral": 0, "negative": -1}))
    out = scored.groupby("topic").agg(popularity=("topic", "size"), sentiment=("s", "mean"))
    return out.reset_index().sort_values("popularity", ascending=False)


def sparkline(values: list[float], color: str, w: int = 120, h: int = 38) -> str:
    if len(values) < 2:
        return ""
    v = np.asarray(values, dtype=float)
    lo, hi = v.min(), v.max()
    rng_ = hi - lo if hi > lo else 1
    xs = np.linspace(2, w - 2, len(v))
    ys = h - 4 - (v - lo) / rng_ * (h - 8)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"2,{h} {pts} {w - 2},{h}"
    gid = "g" + color.strip("#")
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs>'
            f'<linearGradient id="{gid}" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="{color}" stop-opacity="0.35"/>'
            f'<stop offset="100%" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
            f'<polygon points="{area}" fill="url(#{gid})"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="{color}"/></svg>')


def kpi_card(icon, label, value, delta, unit, color, spark, higher_is_better=True, delay=0.0) -> str:
    if higher_is_better is None or abs(delta) < 0.05:
        cls = "flat"
    else:
        cls = "up" if (delta > 0) == higher_is_better else "down"
    arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
    return (f'<div class="kpi" style="--glow:{color}; animation-delay:{delay}s">'
            f'<div class="kpi-top"><span class="kpi-label">{label}</span><span class="kpi-ico">{icon}</span></div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-foot"><div><span class="pill {cls}">{arrow} {delta:+.1f}{unit}</span>'
            f'<span class="kpi-cmp">vs 1ʳᵉ moitié</span></div>{sparkline(spark, color)}</div></div>')


# ==========================================================================
# 3. Barre latérale — filtres
# ==========================================================================
assistants_all = dl.order_assistants(df_all["assistant"].unique())
topics_all = df_all["topic"].value_counts().index.tolist()

with st.sidebar:
    html("""
    <div class="brand"><div class="brand-logo">⚡</div>
      <div><div class="brand-name">SocialPulse</div><div class="brand-sub">Command Center</div></div></div>
    """)
    period = 0
    if has_date:
        html('<div class="side-title">Période</div>')
        period = st.segmented_control("Période", list(RANGE_LABEL), default=0, format_func=RANGE_LABEL.get,
                                      label_visibility="collapsed") or 0
    html('<div class="side-title">Assistants</div>')
    chosen = st.pills("Assistants", assistants_all, selection_mode="multi", default=assistants_all,
                      label_visibility="collapsed")
    html('<div class="side-title">Sentiments</div>')
    sentiments = st.pills("Sentiments", list(SENT_LABEL), selection_mode="multi", default=list(SENT_LABEL),
                          format_func=lambda s: f"{SENT_EMOJI[s]} {SENT_LABEL[s]}", label_visibility="collapsed")
    html('<div class="side-title">Sujets</div>')
    topic_sel = st.multiselect("Sujets", topics_all, default=topics_all, label_visibility="collapsed")

df = df_all
if period and has_date:
    df = df[df["date"] >= df_all["date"].max() - pd.Timedelta(days=period)]
if chosen:
    df = df[df["assistant"].isin(chosen)]
if sentiments:
    df = df[df["sent"].isin(sentiments)]
if topic_sel:
    df = df[df["topic"].isin(topic_sel)]

with st.sidebar:
    html(f"""
    <div class="side-card">
      <b>{fmt_int(len(df))}</b> commentaires dans la sélection<br/>
      sur <b>{fmt_int(len(df_all))}</b> chargés<br/>
      Source : <b>{esc(dl.COMMENTS_FILE)}</b>
    </div>
    """)
    with st.expander("Statut des données"):
        st.write("Mots-clés des sujets : " + ("trouvés" if keywords else "non fournis"))
        for w in warnings:
            st.warning(w)
        if st.button("Recharger les CSV"):
            st.cache_data.clear()
            st.rerun()

# ==========================================================================
# 4. En-tête
# ==========================================================================
scope = ", ".join(chosen) if chosen and len(chosen) < len(assistants_all) else "Tous les assistants"
hl, hr = st.columns([4, 1], vertical_alignment="bottom")
with hl:
    html(f"""
    <div class="hero">
      <span class="eyebrow"><span class="live-dot"></span>{RANGE_LABEL[period]} · {esc(scope)}</span>
      <h1>Ce que les gens pensent<br/><span class="grad">vraiment de l'IA.</span></h1>
      <p>Émotions, sujets et tendances détectés dans les commentaires publics sur ChatGPT, Gemini et Claude.</p>
    </div>
    """)
with hr:
    st.download_button("Exporter les données ↓", data=df.drop(columns=["sent"]).to_csv(index=False).encode("utf-8"),
                       file_name="socialpulse_comments_filtered.csv", mime="text/csv", width="stretch")
    st.write("")

if df.empty:
    st.warning("Aucun commentaire ne correspond aux filtres. Élargis la période ou sélectionne plus d'options.")
    st.stop()

order = dl.order_assistants(df["assistant"].unique())
cmap = {a: acolor(a, order) for a in order}
kpis = get_kpis(df)
topics = get_topics(df)

# ==========================================================================
# 5. Cartes KPI avec sparklines
# ==========================================================================
dated = df[df["date"].notna()] if has_date else df.iloc[0:0]
freq = "D" if kpis["span"] <= 45 else ("W" if kpis["span"] <= 200 else "MS")
if not dated.empty:
    ts = (dated.set_index("date").groupby([pd.Grouper(freq=freq), "sent"]).size()
          .unstack(fill_value=0).reindex(columns=list(SENT_LABEL), fill_value=0).sort_index())
else:
    ts = pd.DataFrame(columns=list(SENT_LABEL))
tot_series = ts.sum(axis=1)
share_ts = ts.div(tot_series.replace(0, np.nan), axis=0).fillna(0)

cards = [
    ("💬", "Commentaires analysés", fmt_int(kpis["total"]), kpis["total_delta"] * 100, " %", C["cyan"],
     tot_series.tolist(), True),
    (SENT_EMOJI["positive"], "Sentiment positif", f"{kpis['split']['positive'] * 100:.1f} %",
     kpis["split_delta"]["positive"] * 100, " pts", SENT_COLORS["positive"], share_ts["positive"].tolist(), True),
    (SENT_EMOJI["negative"], "Sentiment négatif", f"{kpis['split']['negative'] * 100:.1f} %",
     kpis["split_delta"]["negative"] * 100, " pts", SENT_COLORS["negative"], share_ts["negative"].tolist(), False),
    (SENT_EMOJI["neutral"], "Sentiment neutre", f"{kpis['split']['neutral'] * 100:.1f} %",
     kpis["split_delta"]["neutral"] * 100, " pts", SENT_COLORS["neutral"], share_ts["neutral"].tolist(), None),
]
for i, (col, c) in enumerate(zip(st.columns(4), cards)):
    with col:
        html(kpi_card(*c, delay=i * 0.08))

st.write("")

# ==========================================================================
# 6. Activité + Pulse Score
# ==========================================================================
left, right = st.columns([2, 1])
with left:
    with st.container(key="card_activity"):
        card_head("📈", "Activité", "Volume de commentaires par sentiment au fil du temps",
                  badge=f"pas : {FREQ_LABEL[freq]}")
        if ts.empty:
            st.info("Ajoute une colonne `date` à comments.csv pour voir l'évolution dans le temps.")
        else:
            fig = go.Figure()
            for s in ["negative", "neutral", "positive"]:
                fig.add_trace(go.Scatter(
                    x=ts.index, y=ts[s], name=SENT_LABEL[s], mode="lines", stackgroup="one",
                    line=dict(width=2, color=SENT_COLORS[s], shape="spline", smoothing=0.8),
                    hovertemplate="%{y} commentaires<extra>" + SENT_LABEL[s] + "</extra>"))
            fig.update_traces(opacity=0.9)
            style_fig(fig, 340, legend=True)
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

with right:
    with st.container(key="card_pulse"):
        card_head("💓", "Pulse Score", "Indice global d'humeur (0 → 100)", badge="IA")
        score = kpis["pulse"]
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=score,
            number=dict(font=dict(size=46, family="Space Grotesk", color="#E2E8F0"), valueformat=".0f"),
            delta=dict(reference=score - kpis["pulse_delta"], valueformat=".1f",
                       increasing=dict(color="#34D399"), decreasing=dict(color="#FB7185")),
            gauge=dict(shape="angular",
                       axis=dict(range=[0, 100], tickcolor="rgba(0,0,0,0)", tickfont=dict(color="#64748B", size=10)),
                       bar=dict(color=C["cyan"], thickness=0.28), bgcolor="rgba(255,255,255,0.03)", borderwidth=0,
                       steps=[dict(range=[0, 40], color="rgba(251,113,133,0.18)"),
                              dict(range=[40, 60], color="rgba(148,163,184,0.14)"),
                              dict(range=[60, 100], color="rgba(52,211,153,0.18)")],
                       threshold=dict(line=dict(color=C["lime"], width=3), thickness=0.85, value=score))))
        style_fig(fig, 200)
        fig.update_layout(margin=dict(l=20, r=20, t=20, b=0))
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

        donut = go.Figure(go.Pie(
            labels=[SENT_LABEL[k] for k in kpis["split"]], values=list(kpis["split"].values()), hole=0.72,
            marker=dict(colors=[SENT_COLORS[k] for k in kpis["split"]], line=dict(color=C["bg"], width=3)),
            textinfo="none", hovertemplate="%{label} : %{percent}<extra></extra>", sort=False))
        style_fig(donut, 140, legend=True)
        donut.update_layout(legend=dict(orientation="v", x=1.05, y=0.5, yanchor="middle", xanchor="left"),
                            margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(donut, width="stretch", config=PLOTLY_CONFIG, theme=None)

st.write("")

# ==========================================================================
# 7. Insights automatiques
# ==========================================================================
def get_insights() -> list[dict]:
    out = []
    top = topics.iloc[0]
    out.append({"tag": "Tendance", "accent": C["cyan"],
                "text": f"« <b>{safe(top['topic'])}</b> » domine la conversation avec "
                        f"<b>{fmt_int(top['popularity'])}</b> commentaires ({top['popularity'] / len(df) * 100:.0f} %)."})
    d = kpis["split_delta"]["positive"] * 100
    if kpis["span"] >= 2:
        out.append({"tag": "Sentiment", "accent": C["lime"] if d >= 0 else C["coral"],
                    "text": f"Le sentiment positif évolue de <b>{d:+.1f} pts</b> entre la première et la seconde moitié de la période."})
    else:
        out.append({"tag": "Sentiment", "accent": C["lime"],
                    "text": f"<b>{kpis['split']['positive'] * 100:.0f} %</b> des commentaires sont positifs, "
                            f"<b>{kpis['split']['negative'] * 100:.0f} %</b> négatifs."})
    pool = topics[topics["popularity"] >= 10]
    pool = pool if not pool.empty else topics
    worst = pool.sort_values("sentiment").iloc[0]
    out.append({"tag": "Vigilance", "accent": C["coral"],
                "text": f"Le sujet « <b>{safe(worst['topic'])}</b> » a le climat le plus tendu "
                        f"(score <b>{worst['sentiment']:+.2f}</b>, {int(worst['popularity'])} commentaires)."})
    nets = {a: pulse_of(split_sentiment(df[df["assistant"] == a])) for a in order}
    best = max(nets, key=nets.get)
    busiest = df["assistant"].value_counts().index[0]
    out.append({"tag": "Assistants", "accent": C["amber"],
                "text": f"<b>{safe(busiest)}</b> génère le plus de commentaires · "
                        f"<b>{safe(best)}</b> a le meilleur Pulse Score (<b>{nets[best]:.0f}</b>)."})
    return out


with st.container(key="card_insights"):
    card_head("🧠", "Insights automatiques", "Signaux détectés sur la sélection actuelle", badge="auto-généré")
    items = "".join(
        f'<div class="insight" style="--accent:{it["accent"]}; animation-delay:{i * 0.1}s">'
        f'<div class="insight-tag">{it["tag"]}</div><div class="insight-text">{it["text"]}</div></div>'
        for i, it in enumerate(get_insights()))
    html(f'<div class="insights">{items}</div>')

st.write("")

# ==========================================================================
# 8. Assistants face à face
# ==========================================================================
with st.container(key="card_duel"):
    card_head("⚔️", "Assistants face à face", "Volume et répartition des sentiments par assistant", badge="comparaison")
    duel = []
    for i, a in enumerate(order):
        g = df[df["assistant"] == a]
        s = split_sentiment(g)
        net = (s["positive"] - s["negative"]) * 100
        top = g["topic"].value_counts().index[0]
        duel.append(
            f'<div class="insight" style="--accent:{cmap[a]}; animation-delay:{i * 0.1}s">'
            f'<div class="insight-tag">{safe(a)}</div>'
            f'<div class="insight-text"><b>{fmt_int(len(g))}</b> commentaires · net <b>{net:+.0f}</b><br/>'
            f'Sujet n°1 : {safe(top)}</div>'
            f'<div class="sbar"><span style="width:{s["positive"] * 100:.1f}%;background:{SENT_COLORS["positive"]}"></span>'
            f'<span style="width:{s["neutral"] * 100:.1f}%;background:{SENT_COLORS["neutral"]}"></span>'
            f'<span style="width:{s["negative"] * 100:.1f}%;background:{SENT_COLORS["negative"]}"></span></div></div>')
    html(f'<div class="insights">{"".join(duel)}</div>')

st.write("")

# ==========================================================================
# 9. Répartition par assistant (radial) + Carte des sujets (bulles)
# ==========================================================================
col_a, col_b = st.columns([2, 3])
with col_a:
    with st.container(key="card_assistants"):
        card_head("🛰️", "Répartition par assistant", "Commentaires analysés par assistant")
        cnt = df["assistant"].value_counts().reindex(order)
        fig = go.Figure(go.Barpolar(
            r=cnt.values, theta=list(cnt.index),
            marker=dict(color=[cmap[a] for a in cnt.index], line=dict(color=C["bg"], width=2)),
            opacity=0.9, hovertemplate="%{theta} : %{r} commentaires<extra></extra>"))
        style_fig(fig, 340)
        fig.update_layout(polar=dict(
            bgcolor="rgba(0,0,0,0)", hole=0.25,
            radialaxis=dict(showticklabels=False, gridcolor="rgba(148,163,184,0.1)", linecolor="rgba(0,0,0,0)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.08)", linecolor="rgba(148,163,184,0.15)",
                             tickfont=dict(size=12, color="#CBD5E1"))), margin=dict(l=70, r=70, t=30, b=30))
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

with col_b:
    with st.container(key="card_topics"):
        card_head("🔥", "Carte des sujets", "Popularité × sentiment — la taille des bulles reflète le volume",
                  badge="score −1 → +1")
        t = topics.head(15)
        fig = px.scatter(t, x="sentiment", y="popularity", size="popularity", color="sentiment", text="topic",
                         size_max=65, range_color=[-0.5, 0.5],
                         color_continuous_scale=[[0, "#FB7185"], [0.5, "#94A3B8"], [1, "#34D399"]],
                         custom_data=["topic"])
        fig.update_traces(textposition="middle center", textfont=dict(color="#061018", size=10),
                          marker=dict(line=dict(width=0), opacity=0.92),
                          hovertemplate="<b>%{customdata[0]}</b><br>%{y} commentaires · score %{x:+.2f}<extra></extra>")
        style_fig(fig, 340)
        fig.add_vline(x=0, line=dict(color="rgba(148,163,184,0.25)", dash="dot"))
        pad = 0.15
        fig.update_xaxes(range=[t["sentiment"].min() - pad, t["sentiment"].max() + pad], tickformat="+.1f")
        fig.update_yaxes(range=[0, t["popularity"].max() * 1.25])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)
        if keywords:
            with st.expander("Mots-clés des sujets"):
                st.dataframe(pd.DataFrame({"Sujet": t["topic"], "Commentaires": t["popularity"],
                                           "Mots-clés": [keywords.get(x, "") for x in t["topic"]]}),
                             hide_index=True, width="stretch")

st.write("")

# ==========================================================================
# 10. Cartes de chaleur : sujets × assistants
# ==========================================================================
with st.container(key="card_heatmap"):
    card_head("🧩", "Sujets × assistants", "Qui parle de quoi, et avec quelle humeur", badge="aspects")
    min_n = int(st.number_input("Minimum de commentaires par sujet pour afficher le sentiment", 1, 200, 10))
    keep = df["topic"].value_counts().head(10).index.tolist()
    sub = df[df["topic"].isin(keep)]
    share = (pd.crosstab(sub["topic"], sub["assistant"], normalize="columns").reindex(index=keep, columns=order)
             .fillna(0) * 100)
    scored = sub.assign(s=sub["sent"].map({"positive": 100, "neutral": 0, "negative": -100}))
    grp = scored.groupby(["topic", "assistant"]).agg(n=("s", "size"), net=("s", "mean")).reset_index()
    grp.loc[grp["n"] < min_n, "net"] = np.nan
    net = grp.pivot(index="topic", columns="assistant", values="net").reindex(index=keep, columns=order)

    h1, h2 = st.columns(2)
    with h1:
        fig = go.Figure(go.Heatmap(
            z=share.values, x=list(share.columns), y=list(share.index), xgap=3, ygap=3,
            colorscale=[[0, "#0D1424"], [0.4, "#0E7490"], [0.75, "#22D3EE"], [1, "#A3E635"]], showscale=False,
            text=[[f"{v:.0f}%" for v in row] for row in share.values], texttemplate="%{text}",
            hovertemplate="%{y} · %{x} : %{z:.1f} %<extra></extra>"))
        style_fig(fig, 380)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_layout(title=dict(text="Part des commentaires de chaque assistant", font=dict(size=13)),
                          margin=dict(l=4, r=4, t=40, b=4))
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)
    with h2:
        m = float(np.nanmax(np.abs(net.values))) if not np.isnan(net.values).all() else 1.0
        fig = go.Figure(go.Heatmap(
            z=net.values, x=list(net.columns), y=list(net.index), xgap=3, ygap=3, zmin=-m, zmax=m,
            colorscale=[[0, "#FB7185"], [0.5, "#1E293B"], [1, "#34D399"]], showscale=False,
            text=[["" if pd.isna(v) else f"{v:+.0f}" for v in row] for row in net.values], texttemplate="%{text}",
            hovertemplate="%{y} · %{x} : net %{z:+.0f}<extra></extra>"))
        style_fig(fig, 380)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_layout(title=dict(text="Sentiment net (vide = trop peu de commentaires)", font=dict(size=13)),
                          margin=dict(l=4, r=4, t=40, b=4))
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

st.write("")

# ==========================================================================
# 11. Commentaires — flux visuel + tableau
# ==========================================================================
recent = df.sort_values("date", ascending=False) if has_date else df
with st.container(key="card_posts"):
    card_head("🧾", "Analyse des commentaires", "Derniers commentaires classés par le modèle, avec sa confiance",
              badge="flux")
    tab_feed, tab_table = st.tabs(["✨ Flux", "📋 Tableau"])

    def date_str(p) -> str:
        return f"{p['date']:%Y-%m-%d}" if has_date and pd.notna(p["date"]) else ""

    with tab_feed:
        rows = []
        for _, p in recent.head(8).iterrows():
            sc = SENT_COLORS[p["sent"]]
            meta = " · ".join(x for x in [safe(p["assistant"]),
                                          safe(p["source"]) if has_src and pd.notna(p["source"]) else "",
                                          "#" + safe(p["topic"]), date_str(p)] if x)
            conf = ""
            if has_conf and pd.notna(p["confidence"]):
                conf = (f'<div class="conf"><span style="width:{p["confidence"] * 100:.0f}%"></span></div>'
                        f'<span class="conf-lbl">confiance {p["confidence"] * 100:.0f} %</span>')
            rows.append(
                f'<div class="post"><div class="post-av" style="background:{cmap[p["assistant"]]}">'
                f'{safe(str(p["assistant"])[:2].upper())}</div>'
                f'<div><div class="post-meta">{meta}</div><div class="post-text">{safe(p["text"], 240)}</div></div>'
                f'<div class="post-right"><span class="chip" style="color:{sc}; background:{sc}22">'
                f'{SENT_EMOJI[p["sent"]]} {SENT_LABEL[p["sent"]]}</span>{conf}</div></div>')
        html(f'<div class="feed">{"".join(rows)}</div>')

    with tab_table:
        head = "".join(f"<th>{h}</th>" for h in ["Date" if has_date else None, "Assistant",
                                                  "Source" if has_src else None, "Sujet", "Commentaire", "Sentiment",
                                                  "Confiance" if has_conf else None] if h)
        trs = []
        for _, p in recent.head(40).iterrows():
            sc = SENT_COLORS[p["sent"]]
            cells = []
            if has_date:
                cells.append(f'<td class="mono">{date_str(p)}</td>')
            cells.append(f'<td><span class="dot" style="background:{cmap[p["assistant"]]}"></span>{safe(p["assistant"])}</td>')
            if has_src:
                cells.append(f'<td>{safe(p["source"]) if pd.notna(p["source"]) else ""}</td>')
            cells.append(f'<td>#{safe(p["topic"])}</td><td class="txt">{safe(p["text"], 300)}</td>')
            cells.append(f'<td><span class="chip" style="color:{sc}; background:{sc}22">'
                         f'{SENT_EMOJI[p["sent"]]} {SENT_LABEL[p["sent"]]}</span></td>')
            if has_conf:
                cv = p["confidence"]
                cells.append(f'<td><div class="conf"><span style="width:{(0 if pd.isna(cv) else cv) * 100:.0f}%"></span></div>'
                             f'<span class="conf-lbl">{"" if pd.isna(cv) else f"{cv:.2f}"}</span></td>')
            trs.append("<tr>" + "".join(cells) + "</tr>")
        html(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>')
        st.caption("40 derniers commentaires · utilise « Exporter les données » pour obtenir toute la sélection en CSV.")

html(f"""
<div style="text-align:center; color:var(--muted); font-size:.75rem; margin-top:2.5rem; font-family:'JetBrains Mono', monospace; letter-spacing:.12em;">
SOCIALPULSE · COMMAND CENTER · {datetime.now():%Y}
</div>
""")