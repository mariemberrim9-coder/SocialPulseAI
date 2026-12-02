"""SocialPulse AI - modern dark dashboard.  Run from the project root:  streamlit run dashboard/app_modern.py"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_loader as dl

st.set_page_config(page_title="SocialPulse AI", page_icon="📡", layout="wide")

# ------------------------------------------------------------------ theme
BRAND = {"chatgpt": "#10d9a0", "gemini": "#6c8cff", "claude": "#ff8a5b"}
FALLBACK = ["#c084fc", "#22d3ee", "#facc15", "#f472b6"]
SENT_COL = {"pos": "#22d3a0", "neu": "#94a3b8", "neg": "#ff5d73"}
SENT_LBL = {"pos": "Positive", "neu": "Neutral", "neg": "Negative"}
ACCENT = "#7c5cff"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(124,92,255,.28), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,.18), transparent 55%),
    radial-gradient(700px 500px at 50% 110%, rgba(255,138,91,.12), transparent 60%),
    #0b0d17;
  color: #e6e8f2;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1400px; }
section[data-testid="stSidebar"] { background: rgba(15,18,32,.85); border-right: 1px solid rgba(255,255,255,.06); }
h1,h2,h3,h4 { letter-spacing: -.02em; }

.hero { padding: 26px 30px; border-radius: 24px; margin-bottom: 18px;
  background: linear-gradient(135deg, rgba(124,92,255,.35), rgba(34,211,238,.18) 55%, rgba(255,138,91,.18));
  border: 1px solid rgba(255,255,255,.1); backdrop-filter: blur(14px); }
.hero h1 { margin: 0; font-size: 2.3rem; font-weight: 800;
  background: linear-gradient(90deg,#fff,#b8c4ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { margin: 6px 0 0; color: #b6bcd6; font-size: 1rem; }
.pill { display:inline-block; padding: 3px 12px; border-radius: 999px; font-size:.75rem; font-weight:600;
  background: rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.12); margin-right:6px; color:#cfd5ee; }

.card { background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.08);
  border-radius: 20px; padding: 18px 20px; backdrop-filter: blur(10px); height: 100%;
  transition: transform .2s ease, border-color .2s ease; }
.card:hover { transform: translateY(-3px); border-color: rgba(255,255,255,.22); }
.kpi-label { font-size:.78rem; text-transform: uppercase; letter-spacing:.08em; color:#8f97b8; font-weight:600; }
.kpi-value { font-size: 2.3rem; font-weight: 800; line-height: 1.15; margin-top: 4px; }
.kpi-sub { font-size:.82rem; color:#9aa2c2; margin-top: 2px; }
.bar { display:flex; height:10px; border-radius:99px; overflow:hidden; margin-top:12px; background:rgba(255,255,255,.06); }
.bar span { display:block; height:100%; }
.legend { display:flex; gap:12px; font-size:.75rem; color:#9aa2c2; margin-top:8px; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; }

.insight { padding: 12px 16px; border-radius: 14px; margin-bottom: 10px; font-size:.95rem;
  background: linear-gradient(90deg, rgba(124,92,255,.16), rgba(255,255,255,.03));
  border-left: 3px solid #7c5cff; }
.comment { padding: 14px 18px; border-radius: 16px; margin-bottom: 10px;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.07); }
.comment .meta { font-size:.75rem; color:#8f97b8; margin-bottom:6px; display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
.chip { padding:2px 10px; border-radius:99px; font-weight:600; font-size:.72rem; }

.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: none; }
.stTabs [data-baseweb="tab"] { background: rgba(255,255,255,.05); border-radius: 999px; padding: 8px 20px;
  border: 1px solid rgba(255,255,255,.08); color:#cfd5ee; }
.stTabs [aria-selected="true"] { background: linear-gradient(90deg,#7c5cff,#22d3ee) !important; color:#fff !important; border-color: transparent; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
.sec { font-size:1.15rem; font-weight:700; margin: 22px 0 10px; }
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
def acolor(name: str, order: list[str] | None = None) -> str:
    low = str(name).lower()
    for k, v in BRAND.items():
        if k in low:
            return v
    idx = (order or []).index(name) if order and name in order else abs(hash(name))
    return FALLBACK[idx % len(FALLBACK)]


def kind_of(s) -> str:
    s = str(s).lower()
    return "pos" if s.startswith("pos") else "neg" if s.startswith("neg") else "neu"


def net_of(g: pd.DataFrame) -> float:
    return ((g["kind"] == "pos").mean() - (g["kind"] == "neg").mean()) * 100 if len(g) else 0.0


def style(fig: go.Figure, h: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#cfd5ee"), margin=dict(l=10, r=10, t=40, b=10),
        showlegend=legend, legend=dict(orientation="h", y=-0.15, bgcolor="rgba(0,0,0,0)"),
        title=dict(font=dict(size=15)),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def card(label: str, value: str, sub: str = "", color: str = "#fff") -> str:
    return (f'<div class="card"><div class="kpi-label">{escape(label)}</div>'
            f'<div class="kpi-value" style="color:{color}">{value}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


def plot(fig, key=None):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


@st.cache_data(show_spinner=False)
def load(signature: tuple):
    df, warnings = dl.load_comments(dl.DATA_DIR / dl.COMMENTS_FILE)
    return df, warnings, dl.load_topic_keywords(dl.DATA_DIR / dl.TOPICS_FILE)


# ------------------------------------------------------------------ data
try:
    df_all, warnings, keywords = load(dl.file_signature())
except dl.DataError as e:
    st.title("SocialPulse AI")
    st.error(str(e))
    st.info(f"Put `{dl.COMMENTS_FILE}` in `{dl.DATA_DIR}` then reload.")
    st.stop()

df_all = df_all.copy()
df_all["kind"] = df_all["sentiment"].map(kind_of)

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("### 🎛️ Filters")
assistants = dl.order_assistants(df_all["assistant"].unique())
chosen = st.sidebar.multiselect("Assistants", assistants, default=assistants)
df = df_all[df_all["assistant"].isin(chosen)]

if "date" in df_all and df_all["date"].notna().any():
    lo, hi = df_all["date"].min().date(), df_all["date"].max().date()
    rng = st.sidebar.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        df = df[df["date"].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]

st.sidebar.divider()
with st.sidebar.expander("Data status"):
    st.write(f"{len(df_all):,} comments loaded from `{dl.DATA_DIR.name}/{dl.COMMENTS_FILE}`")
    st.write("Topic keywords: " + ("found" if keywords else "not provided"))
    for w in warnings:
        st.warning(w)
    if st.button("Reload CSV files"):
        st.cache_data.clear()
        st.rerun()

# ------------------------------------------------------------------ hero
n_total = len(df)
st.markdown(
    f"""<div class="hero"><h1>📡 SocialPulse AI</h1>
    <p>What people really say about ChatGPT, Gemini and Claude in public comments.</p>
    <div style="margin-top:12px"><span class="pill">{n_total:,} comments</span>
    <span class="pill">{len(chosen)} assistants</span>
    <span class="pill">{df['topic'].nunique() if n_total else 0} topics</span></div></div>""",
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No comments match the current filters. Widen the date range or select more assistants.")
    st.stop()

order = dl.order_assistants(df["assistant"].unique())
cmap = {a: acolor(a, order) for a in order}
has_date = "date" in df and df["date"].notna().any()
tabs = st.tabs(["✨ Overview", "💬 Sentiment", "🧩 Topics", "⚔️ Comparison", "🔎 Explorer"])

# ================================================================== overview
with tabs[0]:
    counts = df["assistant"].value_counts()
    nets = {a: net_of(df[df["assistant"] == a]) for a in order}
    best = max(nets, key=nets.get)
    cols = st.columns(4)
    cols[0].markdown(card("Comments analysed", f"{n_total:,}", "after filters"), unsafe_allow_html=True)
    cols[1].markdown(card("Overall net sentiment", f"{net_of(df):+.1f}", "positive % − negative %",
                          SENT_COL["pos"] if net_of(df) >= 0 else SENT_COL["neg"]), unsafe_allow_html=True)
    cols[2].markdown(card("Most talked about", counts.index[0], f"{counts.iloc[0]:,} comments", cmap[counts.index[0]]),
                     unsafe_allow_html=True)
    cols[3].markdown(card("Best sentiment", best, f"net {nets[best]:+.1f}", cmap[best]), unsafe_allow_html=True)

    st.markdown('<div class="sec">Assistants at a glance</div>', unsafe_allow_html=True)
    acols = st.columns(len(order))
    for col, a in zip(acols, order):
        g = df[df["assistant"] == a]
        p = {k: (g["kind"] == k).mean() * 100 for k in ("pos", "neu", "neg")}
        top_topic = g["topic"].value_counts().index[0]
        col.markdown(
            f"""<div class="card" style="border-top:3px solid {cmap[a]}">
            <div class="kpi-label" style="color:{cmap[a]}">{escape(a)}</div>
            <div class="kpi-value">{len(g):,}</div>
            <div class="kpi-sub">net sentiment <b>{nets[a]:+.1f}</b> · top topic: {escape(str(top_topic))}</div>
            <div class="bar"><span style="width:{p['pos']}%;background:{SENT_COL['pos']}"></span>
            <span style="width:{p['neu']}%;background:{SENT_COL['neu']}"></span>
            <span style="width:{p['neg']}%;background:{SENT_COL['neg']}"></span></div>
            <div class="legend"><span><i class="dot" style="background:{SENT_COL['pos']}"></i>{p['pos']:.0f}%</span>
            <span><i class="dot" style="background:{SENT_COL['neu']}"></i>{p['neu']:.0f}%</span>
            <span><i class="dot" style="background:{SENT_COL['neg']}"></i>{p['neg']:.0f}%</span></div></div>""",
            unsafe_allow_html=True,
        )

    l, r = st.columns(2)
    sc = df["kind"].value_counts().reindex(["pos", "neu", "neg"]).dropna()
    fig = go.Figure(go.Pie(labels=[SENT_LBL[k] for k in sc.index], values=sc.values, hole=.65,
                           marker=dict(colors=[SENT_COL[k] for k in sc.index], line=dict(color="#0b0d17", width=3)),
                           textinfo="percent"))
    fig.add_annotation(text=f"<b>{n_total:,}</b><br>comments", showarrow=False, font=dict(size=18))
    l.markdown('<div class="sec">Sentiment split</div>', unsafe_allow_html=True)
    with l: plot(style(fig, 340))

    r.markdown('<div class="sec">Volume per assistant</div>', unsafe_allow_html=True)
    fig = go.Figure(go.Bar(x=counts.reindex(order).index, y=counts.reindex(order).values,
                           marker=dict(color=[cmap[a] for a in order], cornerradius=12),
                           text=counts.reindex(order).values, textposition="outside"))
    with r: plot(style(fig, 340, legend=False))

# ================================================================== sentiment
with tabs[1]:
    mode = st.radio("Show as", ["Percent", "Count"], horizontal=True)
    ct = pd.crosstab(df["assistant"], df["kind"]).reindex(index=order, columns=["pos", "neu", "neg"], fill_value=0)
    if mode == "Percent":
        ct = ct.div(ct.sum(axis=1), axis=0) * 100
    l, r = st.columns([3, 2])
    fig = go.Figure()
    for k in ("pos", "neu", "neg"):
        fig.add_bar(y=ct.index, x=ct[k], name=SENT_LBL[k], orientation="h", marker=dict(color=SENT_COL[k]),
                    text=ct[k].round(0).astype(int), textposition="inside")
    fig.update_layout(barmode="stack", title="Sentiment by assistant")
    with l: plot(style(fig, 340))

    nv = pd.Series({a: net_of(df[df["assistant"] == a]) for a in order})
    fig = go.Figure(go.Bar(x=nv.index, y=nv.values, marker=dict(
        color=[cmap[a] for a in nv.index], cornerradius=12), text=nv.round(1), textposition="outside"))
    fig.update_layout(title="Net sentiment (pos% − neg%)")
    with r: plot(style(fig, 340, legend=False))

    if has_date:
        st.markdown('<div class="sec">Over time</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        freq = c1.radio("Group by", ["Week", "Month"], horizontal=True)
        metric = c2.radio("Metric", ["Net sentiment", "Comment volume"], horizontal=True)
        d = df.assign(pos=(df["kind"] == "pos") * 1.0, neg=(df["kind"] == "neg") * 1.0)
        g = (d.groupby([pd.Grouper(key="date", freq="W" if freq == "Week" else "MS"), "assistant"])
             .agg(n=("text", "size"), pos=("pos", "mean"), neg=("neg", "mean")).reset_index())
        g["net"] = (g["pos"] - g["neg"]) * 100
        ycol = "net" if metric == "Net sentiment" else "n"
        fig = px.area(g, x="date", y=ycol, color="assistant", color_discrete_map=cmap) if ycol == "n" else \
            px.line(g, x="date", y=ycol, color="assistant", color_discrete_map=cmap, markers=True)
        fig.update_traces(line=dict(width=3)) if ycol == "net" else None
        fig.update_layout(title=f"{metric} per {freq.lower()}", xaxis_title=None, yaxis_title=None)
        plot(style(fig, 400))
    else:
        st.info("Add a `date` column to comments.csv to see sentiment over time.")

# ================================================================== topics
with tabs[2]:
    nt = df["topic"].nunique()
    top_n = st.slider("Topics to show", 3, max(3, nt), min(10, nt))
    overall = df["topic"].value_counts().head(top_n)

    l, r = st.columns([2, 3])
    fig = go.Figure(go.Bar(y=overall.index[::-1], x=overall.values[::-1], orientation="h",
                           marker=dict(color=overall.values[::-1], colorscale=[[0, "#3b2f8f"], [1, "#22d3ee"]],
                                       cornerradius=10), text=overall.values[::-1], textposition="outside"))
    fig.update_layout(title="Most discussed topics")
    with l: plot(style(fig, 430, legend=False))

    tm = df[df["topic"].isin(overall.index)].groupby(["assistant", "topic"]).size().reset_index(name="n")
    fig = px.treemap(tm, path=["assistant", "topic"], values="n", color="assistant", color_discrete_map=cmap)
    fig.update_traces(marker=dict(cornerradius=8), textfont=dict(size=14))
    fig.update_layout(title="Who talks about what (treemap)")
    with r: plot(style(fig, 430, legend=False))

    if keywords:
        with st.expander("🔑 What each topic is about (keywords)"):
            st.dataframe(pd.DataFrame({"Topic": overall.index, "Comments": overall.values,
                                       "Keywords": [keywords.get(t, "") for t in overall.index]}),
                         hide_index=True, width="stretch")

    share = pd.crosstab(df["topic"], df["assistant"], normalize="columns").reindex(columns=order) * 100
    st.markdown('<div class="sec">Most frequent topics per assistant</div>', unsafe_allow_html=True)
    cols = st.columns(len(order))
    for col, a in zip(cols, order):
        s = share[a].dropna().sort_values(ascending=False).head(top_n)
        fig = go.Figure(go.Bar(y=s.index[::-1], x=s.values[::-1], orientation="h",
                               marker=dict(color=cmap[a], cornerradius=8),
                               text=[f"{v:.0f}%" for v in s.values[::-1]], textposition="outside"))
        fig.update_layout(title=dict(text=a, font=dict(color=cmap[a], size=16)))
        with col: plot(style(fig, 400, legend=False), key=f"tp_{a}")

# ================================================================== comparison
with tabs[3]:
    min_n = int(st.number_input("Minimum comments per topic for sentiment scores", 1, 200, 10))
    ts = (df.groupby(["topic", "assistant"]).apply(lambda g: pd.Series({"n": len(g), "net": net_of(g)}),
                                                   include_groups=False).reset_index())
    ts_ok = ts[ts["n"] >= min_n]

    st.markdown('<div class="sec">What stands out</div>', unsafe_allow_html=True)
    ins = []
    for a in order:
        g = df[df["assistant"] == a]
        t = g["topic"].value_counts()
        ins.append(f"<b style='color:{cmap[a]}'>{escape(a)}</b> is mostly discussed for "
                   f"<b>{escape(str(t.index[0]))}</b> ({t.iloc[0] / len(g) * 100:.0f}% of its comments).")
    if not ts_ok.empty:
        hi_, lo_ = ts_ok.loc[ts_ok["net"].idxmax()], ts_ok.loc[ts_ok["net"].idxmin()]
        ins.append(f"🏆 Best-rated aspect: <b>{escape(str(hi_['topic']))}</b> for <b>{escape(hi_['assistant'])}</b> "
                   f"(net {hi_['net']:+.0f}, {int(hi_['n'])} comments).")
        ins.append(f"⚠️ Weakest aspect: <b>{escape(str(lo_['topic']))}</b> for <b>{escape(lo_['assistant'])}</b> "
                   f"(net {lo_['net']:+.0f}, {int(lo_['n'])} comments).")
    for line in ins:
        st.markdown(f'<div class="insight">{line}</div>', unsafe_allow_html=True)

    keep = share.max(axis=1).sort_values(ascending=False).head(8).index
    l, r = st.columns(2)
    fig = go.Figure()
    for a in order:
        v = share.loc[keep, a].fillna(0).tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=list(keep) + [keep[0]], name=a, fill="toself",
                                      line=dict(color=cmap[a], width=2), opacity=.7))
    fig.update_layout(title="Topic profile radar", polar=dict(bgcolor="rgba(0,0,0,0)",
                      radialaxis=dict(gridcolor="rgba(255,255,255,.1)"), angularaxis=dict(gridcolor="rgba(255,255,255,.1)")))
    with l: plot(style(fig, 440))

    net = ts_ok.pivot(index="topic", columns="assistant", values="net").reindex(columns=order)
    net = net.reindex(net.abs().max(axis=1).sort_values(ascending=False).head(12).index) if not net.empty else net
    fig = go.Figure(go.Heatmap(z=net.values, x=net.columns, y=net.index, colorscale="RdYlGn", zmid=0,
                               text=net.round(0).astype("Int64").astype(str).replace("<NA>", ""),
                               texttemplate="%{text}", xgap=4, ygap=4, colorbar=dict(title="net")))
    fig.update_layout(title="Net sentiment by aspect (blank = too few comments)")
    with r: plot(style(fig, 440, legend=False))

    fig = go.Figure(go.Heatmap(z=share.loc[keep].fillna(0).values, x=order, y=list(keep),
                               colorscale=[[0, "#12152a"], [1, "#7c5cff"]], xgap=4, ygap=4,
                               text=share.loc[keep].fillna(0).round(0).astype(int).astype(str) + "%",
                               texttemplate="%{text}"))
    fig.update_layout(title="Aspects discussed (% of each assistant's comments)")
    plot(style(fig, 380, legend=False))

# ================================================================== explorer
with tabs[4]:
    c1, c2, c3, c4 = st.columns([1, 1, 1.4, 1.6])
    f_a = c1.multiselect("Assistant", order)
    f_s = c2.multiselect("Sentiment", dl.SENTIMENTS)
    f_t = c3.multiselect("Topic", sorted(df["topic"].unique()))
    q = c4.text_input("Search text")

    view = df
    if f_a: view = view[view["assistant"].isin(f_a)]
    if f_s: view = view[view["sentiment"].isin(f_s)]
    if f_t: view = view[view["topic"].isin(f_t)]
    if q:   view = view[view["text"].str.contains(q, case=False, regex=False)]

    top_l, top_r = st.columns([3, 1])
    top_l.caption(f"{len(view):,} of {len(df):,} comments")
    layout = top_r.radio("View", ["Cards", "Table"], horizontal=True, label_visibility="collapsed")

    if layout == "Cards":
        for _, row in view.head(40).iterrows():
            k = row["kind"]
            date = f"{row['date']:%Y-%m-%d}" if "date" in row and pd.notna(row.get("date")) else ""
            conf = f"conf. {row['confidence']:.2f}" if "confidence" in row and pd.notna(row.get("confidence")) else ""
            st.markdown(
                f"""<div class="comment"><div class="meta">
                <span class="chip" style="background:{cmap.get(row['assistant'], ACCENT)}22;color:{cmap.get(row['assistant'], ACCENT)}">{escape(str(row['assistant']))}</span>
                <span class="chip" style="background:{SENT_COL[k]}22;color:{SENT_COL[k]}">{escape(str(row['sentiment']))}</span>
                <span class="chip" style="background:rgba(255,255,255,.08)">{escape(str(row['topic']))}</span>
                <span>{date}</span><span>{conf}</span></div>
                <div>{escape(str(row['text']))}</div></div>""",
                unsafe_allow_html=True,
            )
        if len(view) > 40:
            st.caption("Showing the first 40 — refine the filters or switch to Table view.")
    else:
        show = [c for c in ["date", "assistant", "sentiment", "topic", "text", "confidence", "source"] if c in view]
        st.dataframe(
            view[show], hide_index=True, width="stretch", height=520,
            column_config={
                "date": st.column_config.DateColumn(format="YYYY-MM-DD", width="small"),
                "text": st.column_config.TextColumn("Comment", width="large"),
                "confidence": st.column_config.NumberColumn(format="%.2f", width="small"),
            },
        )
    st.download_button("⬇️ Download filtered comments (CSV)", view.drop(columns=["kind"]).to_csv(index=False).encode("utf-8"),
                       "socialpulse_comments_filtered.csv", "text/csv")