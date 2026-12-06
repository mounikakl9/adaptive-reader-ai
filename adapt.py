"""Core logic for AdaptiveReader: text metrics, summarising, and the adaptation policy.

Kept separate from the Streamlit UI so it can be tested without a browser.
"""
import math
import re

FEATURES = ["wpm", "comfort", "zoom_requests", "minutes_active"]
LEVEL_NAMES = {0: "Standard", 1: "Supported", 2: "High support"}

# What the interface looks like at each support level (the "adaptation policy").
PROFILES = {
    0: dict(font_px=18, line_height=1.5, width_ch=75, theme="light", mode="full"),
    1: dict(font_px=22, line_height=1.7, width_ch=62, theme="light", mode="chunked"),
    2: dict(font_px=30, line_height=1.9, width_ch=50, theme="contrast", mode="summary"),
}

STOPWORDS = set(
    "a an the and or but if of to in on for with as at by from is are was were be been it its this that "
    "these those they their them he she we you your i not no so than then there which who what when how "
    "can could may might will would should do does did has have had into over about more most also".split()
)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def count_syllables(word):
    """Rough English syllable counter (vowel groups, silent final e)."""
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def flesch_reading_ease(text):
    """Flesch (1948) Reading Ease: higher = easier. Roughly 0-100."""
    words = re.findall(r"[A-Za-z']+", text)
    sentences = split_sentences(text)
    if not words or not sentences:
        return 0.0
    syll = sum(count_syllables(w) for w in words)
    score = 206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syll / len(words))
    return round(max(0.0, min(100.0, score)), 1)


def summarize(text, ratio=0.4, min_sentences=2):
    """Simple extractive summary: keep the highest-scoring sentences, in original order."""
    sents = split_sentences(text)
    if len(sents) <= min_sentences:
        return sents
    freq = {}
    for w in re.findall(r"[a-z']+", text.lower()):
        if w not in STOPWORDS and len(w) > 2:
            freq[w] = freq.get(w, 0) + 1
    top = max(freq.values()) if freq else 1
    scores = []
    for i, s in enumerate(sents):
        toks = [w for w in re.findall(r"[a-z']+", s.lower()) if w not in STOPWORDS and len(w) > 2]
        base = sum(freq.get(w, 0) / top for w in toks) / (len(toks) ** 0.5 if toks else 1)
        scores.append((base + (0.25 if i == 0 else 0.0), i))  # small bonus for the opening sentence
    k = max(min_sentences, math.ceil(ratio * len(sents)))
    keep = sorted(i for _, i in sorted(scores, reverse=True)[:k])
    return [sents[i] for i in keep]


def chunk_sentences(text, per_chunk=2):
    sents = split_sentences(text)
    return [" ".join(sents[i:i + per_chunk]) for i in range(0, len(sents), per_chunk)]


def feature_row(wpm, comfort, zoom_requests, minutes_active):
    return [float(wpm), float(comfort), float(zoom_requests), float(minutes_active)]


def predict_level(model, row):
    """Return (level, probabilities-by-level) for one feature row."""
    probs = model.predict_proba([row])[0]
    classes = list(model.classes_)
    by_level = {int(c): float(p) for c, p in zip(classes, probs)}
    level = int(classes[int(probs.argmax())])
    return level, by_level


def explain_contributions(pipe, row):
    """Per-feature push toward the predicted class (logistic-regression coefficient x standardised value).

    Positive = this input pushed the model toward the chosen support level; negative = pushed away.
    """
    scaler, clf = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
    z = scaler.transform([row])[0]
    level = int(pipe.predict([row])[0])
    idx = list(clf.classes_).index(level)
    return {f: float(c * v) for f, c, v in zip(FEATURES, clf.coef_[idx], z)}
