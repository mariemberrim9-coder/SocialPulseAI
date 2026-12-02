"""Generates the mock CSVs in data/dashboard/. Delete the output once real results arrive.
Run from the project root:  python dashboard/make_mock_data.py"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "dashboard"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

T = {  # topic -> (keywords, {sentiment: [templates]})
    "Performance & speed": ("fast, slow, latency, response, lag", {
        "Positive": ["{a} answers almost instantly, even on long prompts.", "Really impressed by how fast {a} is lately."],
        "Neutral": ["{a} speed depends on the time of day, nothing unusual.", "Response time of {a} is about what I expected."],
        "Negative": ["{a} has been painfully slow all week.", "Constant lag with {a}, it times out on bigger tasks."]}),
    "Usefulness": ("helpful, useful, productivity, daily, work", {
        "Positive": ["{a} saves me hours every week at work.", "Honestly {a} is the most useful tool I pay for."],
        "Neutral": ["I use {a} for emails and the occasional summary.", "{a} is fine for basic daily stuff."],
        "Negative": ["I tried {a} for work and it wasn't worth the effort.", "{a} just wasn't useful for what I needed."]}),
    "Coding help": ("code, bug, python, debug, programming", {
        "Positive": ["{a} found the bug in my Python script in one go.", "Best coding partner I've had, {a} writes clean code."],
        "Neutral": ["{a} gave me a working snippet but I had to tweak it.", "Using {a} for boilerplate code, it's okay."],
        "Negative": ["{a} kept generating code that doesn't compile.", "Debugging with {a} went in circles for an hour."]}),
    "Accuracy & hallucinations": ("wrong, hallucinate, facts, accurate, sources", {
        "Positive": ["{a} is surprisingly accurate and cites real sources.", "Fact-checked {a} and it was right every time."],
        "Neutral": ["You still need to double-check what {a} says.", "{a} is right most of the time, as with any model."],
        "Negative": ["{a} confidently made up a source that doesn't exist.", "Too many hallucinations from {a} to trust it."]}),
    "Limitations & restrictions": ("limit, refuse, cap, restricted, quota", {
        "Positive": ["{a} handles long files without hitting limits.", "Rarely get blocked by {a}, it's flexible."],
        "Neutral": ["{a} has message limits on the free plan.", "{a} sometimes declines borderline requests."]
        , "Negative": ["Hit the usage cap on {a} again in the middle of work.", "{a} refuses harmless requests all the time."]}),
    "Pricing & access": ("price, free, subscription, plan, cost", {
        "Positive": ["The free tier of {a} is generous.", "{a} Pro is worth every dollar."],
        "Neutral": ["{a} costs about the same as the other assistants.", "Thinking about switching plans on {a}."],
        "Negative": ["{a} subscription is too expensive for what you get.", "Paywalled features on {a} are annoying."]}),
    "Creative writing": ("write, story, creative, tone, style", {
        "Positive": ["{a} writes stories with a real voice.", "Love how {a} adapts to my writing style."],
        "Neutral": ["{a} is okay for first drafts, I edit a lot.", "I use {a} to brainstorm titles."],
        "Negative": ["{a} writing sounds generic and repetitive.", "Every story from {a} ends the same way."]}),
    "Context & memory": ("context, memory, remember, long, conversation", {
        "Positive": ["{a} remembers details across a very long conversation.", "The huge context window of {a} is a game changer."],
        "Neutral": ["{a} memory works fine for short chats.", "Not sure how much context {a} keeps."],
        "Negative": ["{a} forgets what I said ten messages ago.", "{a} loses the thread in long conversations."]}),
    "Privacy & safety": ("privacy, data, safe, trust, security", {
        "Positive": ["I trust {a} more with sensitive data than the others.", "{a} privacy controls are clear and easy."],
        "Neutral": ["Read the data policy of {a}, standard stuff.", "Wondering what {a} does with my chats."],
        "Negative": ["Uneasy about how {a} handles my data.", "{a} privacy settings are confusing and hidden."]}),
}
topics = list(T)

# per-assistant sentiment probs (Pos, Neu, Neg) and topic weights, to give the charts a story
cfg = {
    "ChatGPT": dict(n=420, s=[.46, .30, .24], w=[2, 3, 3, 2, 2, 2.5, 2.5, 1, 1.5]),
    "Gemini":  dict(n=300, s=[.36, .34, .30], w=[3, 2, 2, 2.5, 3, 1.5, 1.5, 1.5, 1.5]),
    "Claude":  dict(n=260, s=[.55, .27, .18], w=[1.5, 2.5, 3.5, 1.5, 3, 1.5, 2.5, 3, 1]),
}
rows = []
for a, c in cfg.items():
    w = np.array(c["w"]) / sum(c["w"])
    for _ in range(c["n"]):
        topic = rng.choice(topics, p=w)
        sent = rng.choice(["Positive", "Neutral", "Negative"], p=c["s"])
        text = rng.choice(T[topic][1][sent]).format(a=a)
        date = pd.Timestamp("2026-08-01") + pd.Timedelta(days=int(rng.integers(0, 120)))
        conf = float(np.clip(rng.normal(.82, .1), .5, .99))
        rows.append(dict(assistant=a, text=text, sentiment=sent, topic=topic, date=date.date(),
                         confidence=round(conf, 2), source=rng.choice(["reddit", "youtube", "x"])))
df = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "comment_id", range(1, len(df) + 1))
df.to_csv(OUT / "comments.csv", index=False)
pd.DataFrame({"topic": topics, "keywords": [T[t][0] for t in topics]}).to_csv(OUT / "topics.csv", index=False)
print(f"Wrote {len(df)} mock comments to {OUT}")
