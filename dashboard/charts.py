"""Plotly figure builders."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_loader import SENTIMENTS, order_assistants
from metrics import sentiment_counts, sentiment_pct

SENTIMENT_COLORS = {"Positive": "#2e9e6b", "Neutral": "#aab2bf", "Negative": "#d6455d"}
ASSISTANT_COLORS = {"ChatGPT": "#0f9d8a", "Gemini": "#3b6fd8", "Claude": "#8a5cc2"}
_FALLBACK = ["#e08a1e", "#6b7280", "#c2410c", "#0e7490"]


def acolors(names) -> dict[str, str]:
    out, extra = {}, iter(_FALLBACK)
    for n in names:
        out[n] = ASSISTANT_COLORS.get(n) or next(extra, "#6b7280")
    return out


def _style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        template="plotly_white", font=dict(size=13),
        legend=dict(title=None, orientation="h", y=-0.15),
        title=dict(font=dict(size=16), x=0),
    )
    return fig


def sentiment_donut(df: pd.DataFrame) -> go.Figure:
    c = df["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
    fig = go.Figure(go.Pie(
        labels=c.index, values=c.values, hole=0.6, sort=False,
        marker=dict(colors=[SENTIMENT_COLORS[s] for s in c.index]),
        textinfo="percent", hovertemplate="%{label}: %{value:,} comments<extra></extra>",
    ))
    fig.update_layout(title="Overall sentiment")
    return _style(fig)


def comments_per_assistant(df: pd.DataFrame) -> go.Figure:
    c = df["assistant"].value_counts().reindex(order_assistants(df["assistant"].unique()))
    fig = px.bar(x=c.index, y=c.values, color=c.index, color_discrete_map=acolors(c.index),
                 text=c.values, labels={"x": "", "y": "Comments"}, title="Comments per assistant")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return _style(fig)


def sentiment_by_assistant(df: pd.DataFrame, mode: str = "Percent") -> go.Figure:
    data = sentiment_pct(df) if mode == "Percent" else sentiment_counts(df)
    fig = go.Figure()
    for s in SENTIMENTS:
        fig.add_bar(name=s, x=data.index, y=data[s], marker_color=SENTIMENT_COLORS[s],
                    text=data[s].round(1 if mode == "Percent" else 0),
                    texttemplate="%{text}%" if mode == "Percent" else "%{text}")
    fig.update_layout(barmode="stack", title=f"Sentiment by assistant ({mode.lower()})",
                      yaxis_title="% of comments" if mode == "Percent" else "Comments")
    return _style(fig, 420)


def net_sentiment_bar(df: pd.DataFrame) -> go.Figure:
    p = sentiment_pct(df)
    net = (p["Positive"] - p["Negative"]).round(1)
    fig = px.bar(x=net.index, y=net.values, color=net.index, color_discrete_map=acolors(net.index),
                 text=net.values, labels={"x": "", "y": "Positive % minus Negative %"},
                 title="Net sentiment")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    fig.add_hline(y=0, line_color="#888")
    return _style(fig)


def trend(df: pd.DataFrame, freq: str, metric: str) -> go.Figure:
    """metric: 'Net sentiment' or 'Comment volume'."""
    d = df.dropna(subset=["date"]).copy()
    d["period"] = d["date"].dt.to_period("W" if freq == "Week" else "M").dt.start_time
    d["pos"], d["neg"] = (d["sentiment"] == "Positive") * 100, (d["sentiment"] == "Negative") * 100
    g = d.groupby(["period", "assistant"]).agg(n=("pos", "size"), pos=("pos", "mean"), neg=("neg", "mean")).reset_index()
    g["Net sentiment"], g["Comment volume"] = g["pos"] - g["neg"], g["n"]
    fig = px.line(g, x="period", y=metric, color="assistant", markers=True,
                  color_discrete_map=acolors(g["assistant"].unique()),
                  category_orders={"assistant": order_assistants(g["assistant"].unique())},
                  labels={"period": "", "assistant": ""}, title=f"{metric} per {freq.lower()}")
    return _style(fig)


def topic_bar(series: pd.Series, title: str, color: str = "#3b6fd8", pct: bool = False) -> go.Figure:
    s = series.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=color,
                           text=s.round(1 if pct else 0), texttemplate="%{text}%" if pct else "%{text}"))
    fig.update_layout(title=title, xaxis_title="% of comments" if pct else "Comments")
    return _style(fig, max(300, 34 * len(s) + 100))


def topic_grouped(share: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    cmap = acolors(share.columns)
    for a in share.columns:
        fig.add_bar(name=a, x=share.index, y=share[a].round(1), marker_color=cmap[a])
    fig.update_layout(barmode="group", title=title, yaxis_title="% of the assistant's comments")
    fig.update_xaxes(tickangle=-30)
    return _style(fig, 440)


def heatmap(m: pd.DataFrame, title: str, diverging: bool = False, suffix: str = "") -> go.Figure:
    kw = dict(color_continuous_scale="RdYlGn", color_continuous_midpoint=0) if diverging else dict(color_continuous_scale="Blues")
    fig = px.imshow(m.round(0), text_auto=".0f", aspect="auto", title=title,
                    labels=dict(color=suffix or "value"), **kw)
    fig.update_xaxes(side="top", title=None)
    fig.update_yaxes(title=None)
    return _style(fig, max(320, 42 * len(m) + 110))
