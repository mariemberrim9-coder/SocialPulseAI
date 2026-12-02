"""Pure pandas helpers: no Streamlit or Plotly in here."""
from __future__ import annotations

import pandas as pd

from data_loader import SENTIMENTS, order_assistants


def sentiment_counts(df: pd.DataFrame) -> pd.DataFrame:
    c = pd.crosstab(df["assistant"], df["sentiment"]).reindex(columns=SENTIMENTS, fill_value=0)
    return c.reindex(order_assistants(c.index))


def sentiment_pct(df: pd.DataFrame) -> pd.DataFrame:
    c = sentiment_counts(df)
    return c.div(c.sum(axis=1).replace(0, float("nan")), axis=0) * 100


def topic_matrix(df: pd.DataFrame, normalize: bool = False) -> pd.DataFrame:
    """Topics (rows) x assistants (columns); normalize -> % of each assistant's comments."""
    m = pd.crosstab(df["topic"], df["assistant"])
    m = m[order_assistants(m.columns)]
    if normalize:
        m = m.div(m.sum(axis=0).replace(0, float("nan")), axis=1) * 100
    return m


def topic_net_sentiment(df: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    """Net sentiment (% positive - % negative) per topic x assistant; NaN if fewer than min_n comments."""
    n = pd.crosstab(df["topic"], df["assistant"])

    def share(label):
        sub = df[df["sentiment"] == label]
        s = pd.crosstab(sub["topic"], sub["assistant"])
        return s.reindex(index=n.index, columns=n.columns).fillna(0)

    net = (share("Positive") - share("Negative")) / n.replace(0, float("nan")) * 100
    return net.where(n >= min_n)[order_assistants(n.columns)]


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    counts, pct = sentiment_counts(df), sentiment_pct(df)
    out = pd.DataFrame({"Comments": counts.sum(axis=1)})
    for s in SENTIMENTS:
        out[f"{s} %"] = pct[s].round(1)
    out["Net sentiment"] = (pct["Positive"] - pct["Negative"]).round(1)
    out["Top topic"] = df.groupby("assistant")["topic"].agg(lambda s: s.value_counts().index[0])
    return out.reset_index().rename(columns={"assistant": "Assistant"})


def insights(df: pd.DataFrame, min_n: int = 10) -> list[str]:
    """Short plain-language takeaways per assistant, computed from the data."""
    lines = []
    share = topic_matrix(df, normalize=True)
    net = topic_net_sentiment(df, min_n)
    for a in share.columns:
        top = share[a].dropna().sort_values(ascending=False).head(2)
        if top.empty:
            continue
        txt = f"**{a}**: people talk most about {top.index[0]} ({top.iloc[0]:.0f}%)"
        if len(top) > 1:
            txt += f" and {top.index[1]} ({top.iloc[1]:.0f}%)"
        col = net[a].dropna()
        if len(col) >= 2:
            txt += f". Most positive on {col.idxmax()} ({col.max():+.0f}), most negative on {col.idxmin()} ({col.min():+.0f})"
        lines.append(txt + ".")
    return lines
