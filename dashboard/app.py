"""SocialPulse · Command Center — tableau de bord d'intelligence sociale (Streamlit).

Lancer :
    pip install streamlit pandas numpy plotly
    streamlit run app.py

Tout est dans ce fichier : thème, données simulées, graphiques et mise en page.
Remplace les fonctions de la section « Données » par tes vraies sources (API, base de données…).
"""
from __future__ import annotations

import textwrap
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Lancement direct possible avec « python app.py » (thème sombre appliqué automatiquement)
if __name__ == "__main__":
    from streamlit import runtime

    if not runtime.exists():
        import subprocess
        import sys

        sys.exit(subprocess.call([
            sys.executable, "-m", "streamlit", "run", __file__,
            "--theme.base", "dark", "--theme.primaryColor", "#22D3EE",
            "--theme.backgroundColor", "#060912", "--theme.secondaryBackgroundColor", "#0B1220",
            "--theme.textColor", "#E2E8F0", "--client.toolbarMode", "viewer",
        ]))

st.set_page_config(
    page_title="SocialPulse · Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================================
# 1. Design system — couleurs, polices, effets
# ==========================================================================
C = {
    "bg": "#060912",
    "surface": "rgba(255,255,255,0.035)",
    "border": "rgba(255,255,255,0.08)",
    "text": "#E2E8F0",
    "muted": "#8391A7",
    "cyan": "#22D3EE",
    "lime": "#A3E635",
    "coral": "#FB7185",
    "amber": "#FBBF24",
    "slate": "#94A3B8",
}
SENT_COLORS = {"positive": "#34D399", "negative": "#FB7185", "neutral": "#94A3B8"}
SENT_LABEL = {"positive": "Positif", "negative": "Négatif", "neutral": "Neutre"}
SENT_EMOJI = {"positive": "😀", "negative": "😠", "neutral": "😐"}

PLATFORM_LABEL = {
    "all": "Toutes les plateformes",
    "twitter": "X / Twitter",
    "instagram": "Instagram",
    "facebook": "Facebook",
    "linkedin": "LinkedIn",
    "reddit": "Reddit",
}
PLATFORM_COLORS = {
    "twitter": "#22D3EE",
    "instagram": "#F472B6",
    "facebook": "#818CF8",
    "linkedin": "#38BDF8",
    "reddit": "#FB923C",
}
PLATFORM_ICON = {"twitter": "𝕏", "instagram": "◎", "facebook": "ƒ", "linkedin": "in", "reddit": "◉"}

RANGE_LABEL = {7: "7 jours", 30: "30 jours", 90: "90 jours"}
FEATURED = ["ai", "tech", "innovation", "climate", "marketing"]
TOPIC_LABEL = {
    "ai": "IA", "tech": "Tech", "innovation": "Innovation",
    "climate": "Climat", "marketing": "Marketing", "sport": "Sport", "music": "Musique", "health": "Santé",
}
WEEKDAYS = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {{
  --bg: {C['bg']}; --surface: {C['surface']}; --border: {C['border']};
  --text: {C['text']}; --muted: {C['muted']};
  --cyan: {C['cyan']}; --lime: {C['lime']}; --coral: {C['coral']}; --amber: {C['amber']};
  --grad: linear-gradient(120deg, var(--cyan) 0%, var(--lime) 100%);
}}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{
  font-family: 'Space Grotesk', system-ui, sans-serif !important;
}}

.stApp {{
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(34,211,238,0.14), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(163,230,53,0.10), transparent 60%),
    radial-gradient(800px 600px at 50% 120%, rgba(251,113,133,0.08), transparent 60%),
    var(--bg);
  color: var(--text);
}}
.stApp::before {{
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: radial-gradient(ellipse at 50% 0%, black 30%, transparent 75%);
}}

header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1440px; }}

/* ---------- Barre latérale ---------- */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, rgba(10,15,28,0.95), rgba(6,9,18,0.98));
  border-right: 1px solid var(--border);
}}
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p {{ color: var(--muted) !important; }}
.brand {{ display:flex; align-items:center; gap:.7rem; margin:.2rem 0 1.6rem; }}
.brand-logo {{
  width:42px; height:42px; border-radius:12px; display:grid; place-items:center;
  background: var(--grad); color:#061018; font-weight:700; font-size:1.3rem;
  box-shadow: 0 0 24px rgba(34,211,238,.45);
}}
.brand-name {{ font-weight:700; font-size:1.15rem; color:var(--text); letter-spacing:-.01em; }}
.brand-sub {{ font-size:.7rem; color:var(--muted); letter-spacing:.18em; text-transform:uppercase; }}
.side-title {{ font-size:.68rem; letter-spacing:.2em; text-transform:uppercase; color:var(--muted);
  margin: 1.4rem 0 .4rem; font-family:'JetBrains Mono', monospace; }}
.side-card {{ margin-top:1.6rem; padding:1rem; border-radius:16px; border:1px solid var(--border);
  background: linear-gradient(135deg, rgba(34,211,238,.08), rgba(163,230,53,.05)); font-size:.82rem; color:var(--muted); }}
.side-card b {{ color: var(--text); }}

/* ---------- Cartes (conteneurs st.container(key="card_…")) ---------- */
[class*="st-key-card"] {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 22px;
  padding: 1.25rem 1.35rem 1rem;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 1px 0 rgba(255,255,255,0.04) inset, 0 20px 50px -30px rgba(0,0,0,.8);
  transition: border-color .25s ease, transform .25s ease;
}}
[class*="st-key-card"]:hover {{ border-color: rgba(34,211,238,0.28); }}

.card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; margin-bottom:.4rem; }}
.card-title {{ font-size:1.02rem; font-weight:600; color:var(--text); display:flex; align-items:center; gap:.55rem; }}
.card-title .ico {{ width:30px; height:30px; border-radius:9px; display:grid; place-items:center;
  background: rgba(34,211,238,.1); border:1px solid rgba(34,211,238,.25); font-size:.9rem; }}
.card-sub {{ font-size:.8rem; color:var(--muted); margin-top:.15rem; }}
.badge {{ font-family:'JetBrains Mono', monospace; font-size:.62rem; letter-spacing:.14em; text-transform:uppercase;
  padding:.3rem .6rem; border-radius:999px; border:1px solid rgba(163,230,53,.35); color:var(--lime);
  background: rgba(163,230,53,.08); white-space:nowrap; }}

/* ---------- En-tête ---------- */
.hero {{ position:relative; padding: .4rem 0 1.6rem; z-index:1; }}
.eyebrow {{ display:inline-flex; align-items:center; gap:.55rem; font-family:'JetBrains Mono', monospace;
  font-size:.7rem; letter-spacing:.2em; text-transform:uppercase; color:var(--muted);
  padding:.35rem .8rem; border:1px solid var(--border); border-radius:999px; background:rgba(255,255,255,.02); }}
.live-dot {{ width:8px; height:8px; border-radius:50%; background:var(--lime); box-shadow:0 0 0 0 rgba(163,230,53,.7);
  animation: pulse 1.8s infinite; }}
@keyframes pulse {{
  0% {{ box-shadow:0 0 0 0 rgba(163,230,53,.6); }}
  70% {{ box-shadow:0 0 0 10px rgba(163,230,53,0); }}
  100% {{ box-shadow:0 0 0 0 rgba(163,230,53,0); }}
}}
.hero h1 {{ font-size: clamp(2.2rem, 4vw, 3.4rem); font-weight:700; letter-spacing:-.035em; line-height:1.05;
  margin:.9rem 0 .5rem; color:var(--text); padding:0; }}
.hero h1 .grad {{ background: linear-gradient(100deg, var(--cyan), var(--lime), var(--cyan)); background-size:200% auto;
  -webkit-background-clip:text; background-clip:text; color:transparent; animation: shine 6s linear infinite; }}
@keyframes shine {{ to {{ background-position: 200% center; }} }}
.hero p {{ color:var(--muted); font-size:1.02rem; max-width:620px; margin:0; }}

/* ---------- Cartes KPI ---------- */
.kpi {{ position:relative; overflow:hidden; border-radius:22px; padding:1.2rem 1.3rem 1rem;
  background: var(--surface); border:1px solid var(--border); backdrop-filter: blur(14px);
  animation: rise .6s ease both; height:100%; }}
.kpi::after {{ content:""; position:absolute; inset:auto -40% -60% auto; width:180px; height:180px; border-radius:50%;
  background: var(--glow); filter: blur(60px); opacity:.35; }}
.kpi-top {{ display:flex; justify-content:space-between; align-items:center; }}
.kpi-label {{ font-size:.78rem; color:var(--muted); letter-spacing:.02em; }}
.kpi-ico {{ font-size:1.25rem; }}
.kpi-value {{ font-size:2.1rem; font-weight:700; letter-spacing:-.03em; margin:.35rem 0 .2rem; color:var(--text); }}
.kpi-foot {{ display:flex; justify-content:space-between; align-items:flex-end; gap:.5rem; }}
.pill {{ font-family:'JetBrains Mono', monospace; font-size:.72rem; font-weight:600; padding:.22rem .55rem; border-radius:999px; }}
.pill.up {{ color:#34D399; background:rgba(52,211,153,.12); }}
.pill.down {{ color:#FB7185; background:rgba(251,113,133,.12); }}
.pill.flat {{ color:#94A3B8; background:rgba(148,163,184,.12); }}
.kpi-cmp {{ font-size:.7rem; color:var(--muted); margin-left:.4rem; }}
@keyframes rise {{ from {{ opacity:0; transform: translateY(12px); }} to {{ opacity:1; transform:none; }} }}

/* ---------- Insights IA ---------- */
.insights {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap:.85rem; margin-top:.6rem; }}
.insight {{ position:relative; padding:1rem 1.05rem; border-radius:16px; background:rgba(255,255,255,.025);
  border:1px solid var(--border); animation: rise .6s ease both; }}
.insight::before {{ content:""; position:absolute; left:0; top:14px; bottom:14px; width:3px; border-radius:3px; background:var(--accent); }}
.insight-tag {{ font-family:'JetBrains Mono', monospace; font-size:.62rem; letter-spacing:.16em; text-transform:uppercase; color:var(--accent); }}
.insight-text {{ font-size:.9rem; color:var(--text); margin-top:.35rem; line-height:1.45; }}
.insight-text b {{ color: var(--accent); font-weight:600; }}

/* ---------- Flux de posts ---------- */
.feed {{ display:flex; flex-direction:column; gap:.6rem; margin-top:.4rem; }}
.post {{ display:grid; grid-template-columns: 40px 1fr auto; gap:.85rem; align-items:center; padding:.75rem .9rem;
  border-radius:14px; background:rgba(255,255,255,.02); border:1px solid var(--border); transition: background .2s; }}
.post:hover {{ background: rgba(34,211,238,.05); }}
.post-av {{ width:40px; height:40px; border-radius:12px; display:grid; place-items:center; font-weight:700;
  color:#061018; font-size:.95rem; }}
.post-meta {{ font-size:.7rem; color:var(--muted); font-family:'JetBrains Mono', monospace; }}
.post-text {{ font-size:.88rem; color:var(--text); margin-top:.15rem; }}
.post-right {{ display:flex; flex-direction:column; align-items:flex-end; gap:.35rem; min-width:120px; }}
.chip {{ font-size:.7rem; font-weight:600; padding:.18rem .55rem; border-radius:999px; }}
.conf {{ width:110px; height:5px; border-radius:5px; background:rgba(255,255,255,.07); overflow:hidden; }}
.conf > span {{ display:block; height:100%; border-radius:5px; background: var(--grad); }}
.conf-lbl {{ font-size:.66rem; color:var(--muted); font-family:'JetBrains Mono', monospace; }}

/* ---------- Widgets Streamlit ---------- */
.stDownloadButton button, .stButton button {{
  background: var(--grad) !important; color:#061018 !important; border:none !important; font-weight:700 !important;
  border-radius: 14px !important; padding:.65rem 1.2rem !important;
  box-shadow: 0 10px 30px -10px rgba(34,211,238,.6) !important; transition: transform .2s ease, box-shadow .2s ease !important;
}}
.stDownloadButton button:hover, .stButton button:hover {{ transform: translateY(-2px); box-shadow: 0 16px 40px -12px rgba(163,230,53,.7) !important; }}
[data-testid="stTabs"] [role="tablist"] {{ gap:.4rem; background:rgba(255,255,255,.03); padding:.3rem; border-radius:14px;
  border:1px solid var(--border) !important; width:fit-content; box-shadow:none !important; }}
[data-testid="stTab"] {{ border-radius:10px; padding:.35rem 1rem; color:var(--muted) !important; }}
[data-testid="stTab"] p {{ color: inherit !important; }}
[data-testid="stTab"][aria-selected="true"] {{ background: rgba(34,211,238,.12) !important; color: var(--text) !important; }}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display:none !important; }}
.tbl-wrap {{ max-height: 420px; overflow:auto; border-radius:14px; border:1px solid var(--border); margin-top:.6rem; }}
.tbl {{ width:100%; border-collapse:collapse; font-size:.84rem; border:none !important; margin:0 !important; }}
.tbl th, .tbl td {{ border-left:none !important; border-right:none !important; border-top:none !important; }}
.tbl th {{ position:sticky; top:0; background:#0B1220; color:var(--muted); font-weight:500; text-align:left;
  font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; padding:.7rem .8rem; border-bottom:1px solid var(--border); }}
.tbl td {{ padding:.6rem .8rem; border-bottom:1px solid rgba(255,255,255,.04); color:var(--text); white-space:nowrap; }}
.tbl td.txt {{ white-space:normal; min-width:260px; }}
.tbl td.mono {{ font-family:'JetBrains Mono', monospace; color:var(--muted); font-size:.75rem; }}
.tbl tr:hover td {{ background: rgba(34,211,238,.04); }}
.tbl .dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.45rem; }}
.tbl .conf {{ width:80px; display:inline-block; vertical-align:middle; margin-right:.4rem; }}
[data-testid="stDataFrame"] {{ border-radius:14px; overflow:hidden; border:1px solid var(--border); }}
/* ---------- Widgets en mode sombre (indépendant du thème Streamlit) ---------- */
[data-testid="stToolbar"], [data-testid="stAppDeployButton"] {{ display:none !important; }}
.stSelectbox [data-rac][role="group"], .stMultiSelect [data-rac][role="group"] {{
  background: rgba(255,255,255,.04) !important; border:1px solid var(--border) !important; border-radius:12px !important; }}
.stSelectbox input, .stMultiSelect input {{ color: var(--text) !important; background: transparent !important; }}
.stSelectbox button, .stMultiSelect button {{ color: var(--muted) !important; }}
.stMultiSelect [data-tag] {{ background: rgba(34,211,238,.12) !important; border:1px solid rgba(34,211,238,.3) !important;
  color: var(--cyan) !important; border-radius:8px !important; }}
.stMultiSelect [data-tag] * {{ color: var(--cyan) !important; }}
section[data-testid="stSidebar"] .stMultiSelect [data-rac][role="group"] {{ max-height: 150px; overflow-y:auto; }}
[role="listbox"], .react-aria-Popover {{ background:#0B1220 !important; border-color: var(--border) !important; color: var(--text) !important; }}
[role="option"] {{ color: var(--text) !important; }}
[role="option"][data-focused], [role="option"][data-hovered], [role="option"]:hover {{ background: rgba(34,211,238,.12) !important; }}
[data-testid="stButtonGroup"] button {{
  background: rgba(255,255,255,.03) !important; color: var(--muted) !important; border:1px solid var(--border) !important;
  transition: all .2s ease; }}
[data-testid="stButtonGroup"] button p {{ color: inherit !important; }}
[data-testid="stButtonGroup"] button[data-selected="true"], [data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"] {{
  background: rgba(34,211,238,.14) !important; color: var(--text) !important; border-color: rgba(34,211,238,.5) !important;
  box-shadow: 0 0 18px -6px rgba(34,211,238,.7); }}
[data-testid="stTabs"] [role="tablist"] {{ gap:.4rem; background:rgba(255,255,255,.03); padding:.3rem; border-radius:14px;
  border:1px solid var(--border) !important; width:fit-content; box-shadow:none !important; }}
[data-testid="stTab"] {{ border-radius:10px; padding:.35rem 1rem; color:var(--muted) !important; }}
[data-testid="stTab"] p {{ color: inherit !important; }}
[data-testid="stTab"][aria-selected="true"] {{ background: rgba(34,211,238,.12) !important; color: var(--text) !important; }}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display:none !important; }}
.tbl-wrap {{ max-height: 420px; overflow:auto; border-radius:14px; border:1px solid var(--border); margin-top:.6rem; }}
.tbl {{ width:100%; border-collapse:collapse; font-size:.84rem; border:none !important; margin:0 !important; }}
.tbl th, .tbl td {{ border-left:none !important; border-right:none !important; border-top:none !important; }}
.tbl th {{ position:sticky; top:0; background:#0B1220; color:var(--muted); font-weight:500; text-align:left;
  font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; padding:.7rem .8rem; border-bottom:1px solid var(--border); }}
.tbl td {{ padding:.6rem .8rem; border-bottom:1px solid rgba(255,255,255,.04); color:var(--text); white-space:nowrap; }}
.tbl td.txt {{ white-space:normal; min-width:260px; }}
.tbl td.mono {{ font-family:'JetBrains Mono', monospace; color:var(--muted); font-size:.75rem; }}
.tbl tr:hover td {{ background: rgba(34,211,238,.04); }}
.tbl .dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.45rem; }}
.tbl .conf {{ width:80px; display:inline-block; vertical-align:middle; margin-right:.4rem; }}
[data-testid="stDataFrame"] {{ border-radius:14px; overflow:hidden; border:1px solid var(--border); }}
/* ---------- Widgets en mode sombre (indépendant du thème Streamlit) ---------- */
[data-testid="stToolbar"], [data-testid="stAppDeployButton"] {{ display:none !important; }}
.stSelectbox [data-rac][role="group"], .stMultiSelect [data-rac][role="group"] {{
  background: rgba(255,255,255,.04) !important; border:1px solid var(--border) !important; border-radius:12px !important; }}
.stSelectbox input, .stMultiSelect input {{ color: var(--text) !important; background: transparent !important; }}
.stSelectbox button, .stMultiSelect button {{ color: var(--muted) !important; }}
.stMultiSelect [data-tag] {{ background: rgba(34,211,238,.12) !important; border:1px solid rgba(34,211,238,.3) !important;
  color: var(--cyan) !important; border-radius:8px !important; }}
.stMultiSelect [data-tag] * {{ color: var(--cyan) !important; }}
section[data-testid="stSidebar"] .stMultiSelect [data-rac][role="group"] {{ max-height: 150px; overflow-y:auto; }}
[role="listbox"], .react-aria-Popover {{ background:#0B1220 !important; border-color: var(--border) !important; color: var(--text) !important; }}
[role="option"] {{ color: var(--text) !important; }}
[role="option"][data-focused], [role="option"][data-hovered], [role="option"]:hover {{ background: rgba(34,211,238,.12) !important; }}
[data-testid="stButtonGroup"] button, [data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-pills"],
[data-testid="stBaseButton-segmented_controlActive"], [data-testid="stBaseButton-pillsActive"] {{
  background: rgba(255,255,255,.03) !important; color: var(--muted) !important; border:1px solid var(--border) !important; }}
[data-testid="stBaseButton-segmented_controlActive"], [data-testid="stBaseButton-pillsActive"] {{
  background: rgba(34,211,238,.14) !important; color: var(--text) !important; border-color: rgba(34,211,238,.45) !important;
  box-shadow: 0 0 18px -6px rgba(34,211,238,.6); }}
[data-testid="stBaseButton-segmented_controlActive"] p, [data-testid="stBaseButton-pillsActive"] p {{ color: var(--text) !important; }}
[data-testid="stAlert"] {{ background: rgba(34,211,238,.06) !important; color: var(--text) !important; border-radius:14px; }}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


def html(markup: str) -> None:
    """Affiche du HTML sans que l'indentation soit interprétée comme du code Markdown."""
    clean = "\n".join(line.strip() for line in textwrap.dedent(markup).splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def card_head(icon: str, title: str, subtitle: str, badge: str | None = None) -> None:
    badge_html = f'<span class="badge">{badge}</span>' if badge else ""
    html(f"""
    <div class="card-head">
      <div>
        <div class="card-title"><span class="ico">{icon}</span>{title}</div>
        <div class="card-sub">{subtitle}</div>
      </div>
      {badge_html}
    </div>
    """)


def style_fig(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Space Grotesk, sans-serif", color="#A8B3C7", size=12),
        margin=dict(l=4, r=4, t=10, b=4),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0B1220", bordercolor=C["cyan"], font=dict(family="Space Grotesk", color="#E2E8F0")),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,0.06)", title=None)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.08)", zeroline=False, title=None)
    return fig


PLOTLY_CONFIG = {"displayModeBar": False}


# ==========================================================================
# 2. Données simulées — remplace par tes vraies sources
# ==========================================================================
POST_TEMPLATES = {
    "ai": {"positive": ["Les nouveaux modèles d'IA changent complètement notre façon de travailler 🚀",
                        "Conférence passionnante sur l'IA générative ce matin"],
           "negative": ["Encore un outil IA qui promet tout et ne livre rien…",
                        "L'IA qui remplace le service client, quelle frustration"],
           "neutral": ["Quelqu'un a testé le dernier assistant IA sorti cette semaine ?"]},
    "tech": {"positive": ["Le nouveau smartphone est enfin là et il est bluffant",
                          "Petit thread sur les frameworks web à suivre cette année 🧵"],
             "negative": ["Panne géante chez un fournisseur cloud, tout est bloqué",
                          "Mise à jour ratée, l'appli plante sans arrêt"],
             "neutral": ["Keynote prévue demain à 19 h, on verra ce qui est annoncé"]},
    "innovation": {"positive": ["Cette start-up locale vient de lever 10 M€, bravo l'équipe !",
                                "Prototype impressionnant présenté au salon aujourd'hui"],
                   "negative": ["Encore un « produit révolutionnaire » qui copie l'existant"],
                   "neutral": ["L'innovation ouverte, vrai levier ou simple buzzword ?"]},
    "climate": {"positive": ["Super initiative de reforestation dans notre région 🌱"],
                "negative": ["Record de chaleur battu encore cette semaine, inquiétant",
                             "Toujours aucune mesure concrète après le sommet climat"],
                "neutral": ["Le rapport climat sort demain, à suivre de près"]},
    "marketing": {"positive": ["Cette campagne de pub est juste brillante",
                               "Nos chiffres d'engagement ont doublé ce trimestre 📈"],
                  "negative": ["Trop de publicités ciblées, ça devient étouffant"],
                  "neutral": ["Quels KPI suivez-vous pour vos campagnes social ads ?"]},
    "sport": {"positive": ["Quel match hier soir, ambiance incroyable !"],
              "negative": ["Arbitrage catastrophique encore une fois"],
              "neutral": ["Le calendrier de la saison prochaine est publié"]},
    "music": {"positive": ["Le nouvel album tourne en boucle depuis ce matin 🎧"],
              "negative": ["Concert annulé à la dernière minute, très déçu"],
              "neutral": ["La programmation du festival sera dévoilée vendredi"]},
    "health": {"positive": ["Conseils simples pour mieux dormir, ça marche vraiment"],
               "negative": ["Les délais pour un rendez-vous médical explosent"],
               "neutral": ["Nouvelle étude publiée sur l'activité physique et le stress"]},
}
AUTHORS = ["Léa M.", "Karim B.", "Sofia R.", "Yanis T.", "Inès D.", "Hugo P.", "Amira K.", "Lucas V.", "Nora S.", "Adam F."]


@st.cache_data
def load_posts(range_days: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 1500 * range_days // 7
    platforms = [p for p in PLATFORM_LABEL if p != "all"]
    topics = FEATURED + ["sport", "music", "health"]

    # Heures de publication réalistes : pics le midi et le soir
    hour_w = np.array([1, .6, .4, .3, .3, .5, 1, 2, 3, 3.5, 3.5, 4, 5, 4.5, 3.5, 3.5, 4, 5, 6, 6.5, 6, 5, 3.5, 2])
    hours = rng.choice(24, n, p=hour_w / hour_w.sum())
    days = rng.integers(0, range_days, n)
    dates = (pd.Timestamp.today().normalize() - pd.to_timedelta(days, unit="D")
             + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(rng.integers(0, 60, n), unit="min"))

    now = pd.Timestamp.now()
    dates = pd.DatetimeIndex(dates)
    dates = dates.where(dates <= now, dates - pd.Timedelta(days=1))

    topic = rng.choice(topics, n, p=[.2, .16, .12, .12, .1, .1, .1, .1])
    # Le sentiment varie selon le sujet et devient un peu plus positif sur la période récente
    base_pos = pd.Series(topic).map({"ai": .5, "tech": .45, "innovation": .6, "climate": .26, "marketing": .42,
                                     "sport": .5, "music": .68, "health": .38}).to_numpy()
    recent_boost = 0.08 * (1 - days / max(range_days, 1))
    p_pos = np.clip(base_pos + recent_boost, .05, .9)
    p_neg = np.clip((1 - p_pos) * .45, .03, .6)
    u = rng.random(n)
    sentiment = np.where(u < p_pos, "positive", np.where(u < p_pos + p_neg, "negative", "neutral"))

    df = pd.DataFrame({
        "date": dates,
        "platform": rng.choice(platforms, n, p=[.28, .24, .18, .14, .16]),
        "topic": topic,
        "sentiment": sentiment,
        "confidence": rng.uniform(0.62, 0.99, n).round(2),
        "author": rng.choice(AUTHORS, n),
        "text": [rng.choice(POST_TEMPLATES[t][s]) for t, s in zip(topic, sentiment)],
    })
    return df.sort_values("date", ascending=False).reset_index(drop=True)


def split_sentiment(d: pd.DataFrame) -> dict:
    s = d["sentiment"].value_counts(normalize=True)
    return {k: float(s.get(k, 0)) for k in ("positive", "negative", "neutral")}


def get_kpis(df: pd.DataFrame, range_days: int) -> dict:
    if df.empty:
        z = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
        return {"total": 0, "total_delta": 0.0, "split": z, "split_delta": z, "pulse": 50.0, "pulse_delta": 0.0}
    cutoff = df["date"].max() - pd.Timedelta(days=range_days / 2)
    cur, prev = df[df["date"] >= cutoff], df[df["date"] < cutoff]
    s_cur, s_prev, s_all = split_sentiment(cur), split_sentiment(prev), split_sentiment(df)

    def pulse(s: dict) -> float:  # score 0–100 : 50 = équilibre, 100 = 100 % positif
        return (s["positive"] - s["negative"] + 1) / 2 * 100

    return {
        "total": len(df),
        "total_delta": (len(cur) - len(prev)) / max(len(prev), 1),
        "split": s_all,
        "split_delta": {k: s_cur[k] - s_prev[k] for k in s_cur},
        "pulse": pulse(s_all),
        "pulse_delta": pulse(s_cur) - pulse(s_prev),
    }


def get_topics(df: pd.DataFrame) -> pd.DataFrame:
    scored = df.assign(s=df["sentiment"].map({"positive": 1, "neutral": 0, "negative": -1}))
    out = scored.groupby("topic").agg(popularity=("topic", "size"), sentiment=("s", "mean"))
    return out.reset_index().sort_values("popularity", ascending=False)


def get_insights(df: pd.DataFrame, kpis: dict) -> list[dict]:
    if df.empty:
        return [{"tag": "Info", "accent": C["slate"], "text": "Aucune donnée pour ces filtres."}]
    out = []
    topics = get_topics(df)
    top = topics.iloc[0]
    out.append({"tag": "Tendance", "accent": C["cyan"],
                "text": f"« <b>{TOPIC_LABEL.get(top['topic'], top['topic'])}</b> » domine la conversation avec "
                        f"<b>{int(top['popularity']):,}</b> posts.".replace(",", " ")})
    d = kpis["split_delta"]["positive"] * 100
    out.append({"tag": "Sentiment", "accent": C["lime"] if d >= 0 else C["coral"],
                "text": f"Le sentiment positif évolue de <b>{d:+.1f} pts</b> par rapport à la période précédente."})
    worst = topics.sort_values("sentiment").iloc[0]
    out.append({"tag": "Vigilance", "accent": C["coral"],
                "text": f"Le sujet « <b>{TOPIC_LABEL.get(worst['topic'], worst['topic'])}</b> » a le climat le plus "
                        f"tendu (score <b>{worst['sentiment']:+.2f}</b>)."})
    peak = int(df["date"].dt.hour.value_counts().idxmax())
    best = df.groupby("platform").size().idxmax()
    out.append({"tag": "Timing", "accent": C["amber"],
                "text": f"Pic d'activité vers <b>{peak} h</b> · <b>{PLATFORM_LABEL[best]}</b> est la plateforme la plus active."})
    return out


def sparkline(values: list[float], color: str, w: int = 120, h: int = 38) -> str:
    """Mini-graphique SVG pour les cartes KPI."""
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
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<defs><linearGradient id="{gid}" x1="0" x2="0" y1="0" y2="1">'
            f'<stop offset="0%" stop-color="{color}" stop-opacity="0.35"/>'
            f'<stop offset="100%" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
            f'<polygon points="{area}" fill="url(#{gid})"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="{color}"/></svg>')


def kpi_card(icon: str, label: str, value: str, delta: float, unit: str, color: str,
             spark: list[float], higher_is_better: bool | None = True, delay: float = 0) -> str:
    if higher_is_better is None or abs(delta) < 0.05:
        cls = "flat"
    else:
        cls = "up" if (delta > 0) == higher_is_better else "down"
    arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
    return (f'<div class="kpi" style="--glow:{color}; animation-delay:{delay}s">'
            f'<div class="kpi-top"><span class="kpi-label">{label}</span><span class="kpi-ico">{icon}</span></div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-foot"><div><span class="pill {cls}">{arrow} {delta:+.1f}{unit}</span>'
            f'<span class="kpi-cmp">vs période préc.</span></div>{sparkline(spark, color)}</div></div>')


def fmt_int(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


def time_ago(ts: pd.Timestamp) -> str:
    mins = int((datetime.now() - ts.to_pydatetime()).total_seconds() // 60)
    if mins < 1:
        return "à l'instant"
    if mins < 60:
        return f"il y a {mins} min"
    if mins < 60 * 24:
        return f"il y a {mins // 60} h"
    return f"il y a {mins // (60 * 24)} j"


# ==========================================================================
# 3. Barre latérale — marque + filtres
# ==========================================================================
with st.sidebar:
    html("""
    <div class="brand">
      <div class="brand-logo">⚡</div>
      <div><div class="brand-name">SocialPulse</div><div class="brand-sub">Command Center</div></div>
    </div>
    """)
    html('<div class="side-title">Période</div>')
    range_days = st.segmented_control("Période", list(RANGE_LABEL), default=30,
                                      format_func=RANGE_LABEL.get, label_visibility="collapsed") or 30
    html('<div class="side-title">Plateforme</div>')
    platform = st.selectbox("Plateforme", list(PLATFORM_LABEL), format_func=PLATFORM_LABEL.get,
                            label_visibility="collapsed")
    html('<div class="side-title">Sentiments</div>')
    sentiments = st.pills("Sentiments", list(SENT_LABEL), selection_mode="multi", default=list(SENT_LABEL),
                          format_func=lambda s: f"{SENT_EMOJI[s]} {SENT_LABEL[s]}", label_visibility="collapsed")
    html('<div class="side-title">Sujets suivis</div>')
    topic_sel = st.multiselect("Sujets", list(TOPIC_LABEL), default=list(TOPIC_LABEL),
                               format_func=TOPIC_LABEL.get, label_visibility="collapsed")

raw = load_posts(range_days)
df = raw.copy()
if platform != "all":
    df = df[df["platform"] == platform]
if sentiments:
    df = df[df["sentiment"].isin(sentiments)]
if topic_sel:
    df = df[df["topic"].isin(topic_sel)]

kpis = get_kpis(df, range_days)
topics = get_topics(df)
insights = get_insights(df, kpis)

with st.sidebar:
    html(f"""
    <div class="side-card">
      <b>{fmt_int(len(df))}</b> posts dans la sélection<br/>
      Dernière mise à jour : <b>{datetime.now():%H:%M}</b><br/>
      Modèle NLP : <b>v2.4 · multilingue</b>
    </div>
    """)

# ==========================================================================
# 4. En-tête
# ==========================================================================
hl, hr = st.columns([4, 1], vertical_alignment="bottom")
with hl:
    html(f"""
    <div class="hero">
      <span class="eyebrow"><span class="live-dot"></span>Live · {RANGE_LABEL[range_days]} · {PLATFORM_LABEL[platform]}</span>
      <h1>Le pouls de vos réseaux,<br/><span class="grad">en temps réel.</span></h1>
      <p>Volume, émotions et tendances détectés par l'IA sur l'ensemble de vos plateformes sociales.</p>
    </div>
    """)
with hr:
    st.download_button("Exporter le rapport ↓", data=df.to_csv(index=False).encode("utf-8"),
                       file_name="socialpulse_report.csv", mime="text/csv", width="stretch")
    st.write("")

# ==========================================================================
# 5. Cartes KPI avec sparklines
# ==========================================================================
freq = "6h" if range_days == 7 else ("D" if range_days == 30 else "3D")
ts = (df.set_index("date").groupby([pd.Grouper(freq=freq), "sentiment"]).size()
      .unstack(fill_value=0).reindex(columns=list(SENT_LABEL), fill_value=0).sort_index())
tot_series = ts.sum(axis=1)
share = ts.div(tot_series.replace(0, np.nan), axis=0).fillna(0)

cards = [
    ("📡", "Posts analysés", fmt_int(kpis["total"]), kpis["total_delta"] * 100, " %", C["cyan"],
     tot_series.tolist(), True),
    (SENT_EMOJI["positive"], "Sentiment positif", f"{kpis['split']['positive'] * 100:.1f} %",
     kpis["split_delta"]["positive"] * 100, " pts", SENT_COLORS["positive"], share["positive"].tolist(), True),
    (SENT_EMOJI["negative"], "Sentiment négatif", f"{kpis['split']['negative'] * 100:.1f} %",
     kpis["split_delta"]["negative"] * 100, " pts", SENT_COLORS["negative"], share["negative"].tolist(), False),
    (SENT_EMOJI["neutral"], "Sentiment neutre", f"{kpis['split']['neutral'] * 100:.1f} %",
     kpis["split_delta"]["neutral"] * 100, " pts", SENT_COLORS["neutral"], share["neutral"].tolist(), None),
]
for i, (col, card) in enumerate(zip(st.columns(4), cards)):
    with col:
        html(kpi_card(*card, delay=i * 0.08))

st.write("")

# ==========================================================================
# 6. Activité + Pulse Score
# ==========================================================================
left, right = st.columns([2, 1])
with left:
    with st.container(key="card_activity"):
        card_head("📈", "Activité sociale", "Volume de posts par sentiment au fil du temps", badge=f"pas : {freq}")
        fig = go.Figure()
        for s in ["negative", "neutral", "positive"]:
            fig.add_trace(go.Scatter(
                x=ts.index, y=ts[s], name=SENT_LABEL[s], mode="lines", stackgroup="one",
                line=dict(width=2, color=SENT_COLORS[s], shape="spline", smoothing=0.8),
                hovertemplate="%{y} posts<extra>" + SENT_LABEL[s] + "</extra>",
            ))
        fig.update_traces(opacity=0.9)
        style_fig(fig, 340, legend=True)
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

with right:
    with st.container(key="card_pulse"):
        card_head("💓", "Pulse Score", "Indice global d'humeur (0 → 100)", badge="IA")
        score = kpis["pulse"]
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=score,
            number=dict(font=dict(size=46, family="Space Grotesk", color="#E2E8F0"), valueformat=".0f"),
            delta=dict(reference=score - kpis["pulse_delta"], valueformat=".1f",
                       increasing=dict(color="#34D399"), decreasing=dict(color="#FB7185")),
            gauge=dict(
                shape="angular",
                axis=dict(range=[0, 100], tickcolor="rgba(0,0,0,0)", tickfont=dict(color="#64748B", size=10)),
                bar=dict(color=C["cyan"], thickness=0.28),
                bgcolor="rgba(255,255,255,0.03)",
                borderwidth=0,
                steps=[dict(range=[0, 40], color="rgba(251,113,133,0.18)"),
                       dict(range=[40, 60], color="rgba(148,163,184,0.14)"),
                       dict(range=[60, 100], color="rgba(52,211,153,0.18)")],
                threshold=dict(line=dict(color=C["lime"], width=3), thickness=0.85, value=score),
            ),
        ))
        style_fig(fig, 200)
        fig.update_layout(margin=dict(l=20, r=20, t=20, b=0))
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

        donut = go.Figure(go.Pie(
            labels=[SENT_LABEL[k] for k in kpis["split"]], values=list(kpis["split"].values()), hole=0.72,
            marker=dict(colors=[SENT_COLORS[k] for k in kpis["split"]], line=dict(color=C["bg"], width=3)),
            textinfo="none", hovertemplate="%{label} : %{percent}<extra></extra>", sort=False,
        ))
        style_fig(donut, 140, legend=True)
        donut.update_layout(legend=dict(orientation="v", x=1.05, y=0.5, yanchor="middle", xanchor="left"),
                            margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(donut, width="stretch", config=PLOTLY_CONFIG, theme=None)

st.write("")

# ==========================================================================
# 7. Insights IA
# ==========================================================================
with st.container(key="card_insights"):
    card_head("🧠", "Insights de l'IA", "Signaux détectés automatiquement sur la période sélectionnée",
              badge="auto-généré")
    items = "".join(
        f'<div class="insight" style="--accent:{it["accent"]}; animation-delay:{i * 0.1}s">'
        f'<div class="insight-tag">{it["tag"]}</div><div class="insight-text">{it["text"]}</div></div>'
        for i, it in enumerate(insights)
    )
    html(f'<div class="insights">{items}</div>')

st.write("")

# ==========================================================================
# 8. Plateformes (radial) + Carte des sujets (bulles)
# ==========================================================================
col_a, col_b = st.columns([2, 3])
with col_a:
    with st.container(key="card_platforms"):
        card_head("🛰️", "Répartition par plateforme", "Posts analysés par réseau")
        plat = df.groupby("platform").size().reindex(list(PLATFORM_COLORS), fill_value=0)
        fig = go.Figure(go.Barpolar(
            r=plat.values, theta=[PLATFORM_LABEL[p] for p in plat.index],
            marker=dict(color=[PLATFORM_COLORS[p] for p in plat.index], line=dict(color=C["bg"], width=2)),
            opacity=0.9, hovertemplate="%{theta} : %{r} posts<extra></extra>",
        ))
        style_fig(fig, 340)
        fig.update_layout(polar=dict(
            bgcolor="rgba(0,0,0,0)", hole=0.25,
            radialaxis=dict(showticklabels=False, gridcolor="rgba(148,163,184,0.1)", linecolor="rgba(0,0,0,0)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.08)", linecolor="rgba(148,163,184,0.15)",
                             tickfont=dict(size=11, color="#CBD5E1")),
        ), margin=dict(l=70, r=70, t=30, b=30))
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

with col_b:
    with st.container(key="card_topics"):
        card_head("🔥", "Carte des sujets", "Popularité × sentiment — la taille des bulles reflète le volume",
                  badge="score −1 → +1")
        if topics.empty:
            st.info("Aucun sujet pour ces filtres.")
        else:
            t = topics.assign(label=topics["topic"].map(TOPIC_LABEL))
            fig = px.scatter(
                t, x="sentiment", y="popularity", size="popularity", color="sentiment", text="label",
                size_max=70, range_color=[-0.5, 0.5],
                color_continuous_scale=[[0, "#FB7185"], [0.5, "#94A3B8"], [1, "#34D399"]],
                custom_data=["label"],
            )
            fig.update_traces(textposition="middle center", textfont=dict(color="#061018", size=11),
                              marker=dict(line=dict(width=0), opacity=0.92),
                              hovertemplate="<b>%{customdata[0]}</b><br>%{y} posts · score %{x:+.2f}<extra></extra>")
            style_fig(fig, 340)
            fig.add_vline(x=0, line=dict(color="rgba(148,163,184,0.25)", dash="dot"))
            pad = 0.15
            fig.update_xaxes(range=[t["sentiment"].min() - pad, t["sentiment"].max() + pad], tickformat="+.1f")
            fig.update_yaxes(range=[0, t["popularity"].max() * 1.25])
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

st.write("")

# ==========================================================================
# 9. Carte de chaleur des heures d'activité
# ==========================================================================
with st.container(key="card_heatmap"):
    card_head("🕒", "Quand votre audience parle-t-elle ?", "Intensité des publications par jour et par heure",
              badge="meilleur créneau")
    heat = (df.assign(wd=df["date"].dt.weekday, h=df["date"].dt.hour)
            .groupby(["wd", "h"]).size().unstack(fill_value=0)
            .reindex(index=range(7), columns=range(24), fill_value=0))
    fig = go.Figure(go.Heatmap(
        z=heat.values, x=[f"{h:02d}h" for h in range(24)], y=WEEKDAYS, xgap=3, ygap=3,
        colorscale=[[0, "#0D1424"], [0.4, "#0E7490"], [0.75, "#22D3EE"], [1, "#A3E635"]],
        showscale=False, hovertemplate="%{y} · %{x} : %{z} posts<extra></extra>",
    ))
    style_fig(fig, 260)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

st.write("")

# ==========================================================================
# 10. Posts récents — flux visuel + tableau détaillé
# ==========================================================================
with st.container(key="card_posts"):
    card_head("🧾", "Analyse des posts récents", "Derniers posts classés par le modèle, avec son niveau de confiance",
              badge="flux live")
    tab_feed, tab_table = st.tabs(["✨ Flux", "📋 Tableau"])
    with tab_feed:
        rows = []
        for _, p in df.head(8).iterrows():
            sc = SENT_COLORS[p["sentiment"]]
            initials = "".join(w[0] for w in p["author"].replace(".", "").split())[:2]
            rows.append(
                f'<div class="post">'
                f'<div class="post-av" style="background:{PLATFORM_COLORS[p["platform"]]}">{initials}</div>'
                f'<div><div class="post-meta">{PLATFORM_ICON[p["platform"]]} {PLATFORM_LABEL[p["platform"]]} · '
                f'{p["author"]} · #{TOPIC_LABEL[p["topic"]]} · {time_ago(p["date"])}</div>'
                f'<div class="post-text">{p["text"]}</div></div>'
                f'<div class="post-right"><span class="chip" style="color:{sc}; background:{sc}22">'
                f'{SENT_EMOJI[p["sentiment"]]} {SENT_LABEL[p["sentiment"]]}</span>'
                f'<div class="conf"><span style="width:{p["confidence"] * 100:.0f}%"></span></div>'
                f'<span class="conf-lbl">confiance {p["confidence"] * 100:.0f} %</span></div></div>'
            )
        html(f'<div class="feed">{"".join(rows) or "<p>Aucun post pour ces filtres.</p>"}</div>')
    with tab_table:
        trs = []
        for _, p in df.head(40).iterrows():
            sc = SENT_COLORS[p["sentiment"]]
            trs.append(
                f'<tr><td class="mono">{p["date"]:%d/%m %H:%M}</td>'
                f'<td><span class="dot" style="background:{PLATFORM_COLORS[p["platform"]]}"></span>{PLATFORM_LABEL[p["platform"]]}</td>'
                f'<td>{p["author"]}</td><td>#{TOPIC_LABEL[p["topic"]]}</td><td class="txt">{p["text"]}</td>'
                f'<td><span class="chip" style="color:{sc}; background:{sc}22">{SENT_EMOJI[p["sentiment"]]} {SENT_LABEL[p["sentiment"]]}</span></td>'
                f'<td><div class="conf"><span style="width:{p["confidence"] * 100:.0f}%"></span></div>'
                f'<span class="conf-lbl">{p["confidence"]:.2f}</span></td></tr>'
            )
        html('<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Date</th><th>Plateforme</th><th>Auteur</th>'
             '<th>Sujet</th><th>Post</th><th>Sentiment</th><th>Confiance</th></tr></thead>'
             f'<tbody>{"".join(trs)}</tbody></table></div>')
        st.caption("40 derniers posts · utilisez « Exporter le rapport » pour obtenir toutes les données en CSV.")

html(f"""
<div style="text-align:center; color:var(--muted); font-size:.75rem; margin-top:2.5rem; font-family:'JetBrains Mono', monospace; letter-spacing:.12em;">
SOCIALPULSE · COMMAND CENTER · {datetime.now():%Y}
</div>
""")