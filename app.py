"""AdaptiveReader: a reading interface that adapts itself (font, spacing, contrast, text length)
using a small machine-learning model, while explaining every change and keeping the user in control."""
import json
import os
import time
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components  # CHANGE 4

from adapt import (FEATURES, LEVEL_NAMES, PROFILES, chunk_sentences, explain_contributions, feature_row,
                   flesch_reading_ease, predict_level, split_sentences, summarize)

st.set_page_config(page_title="AdaptiveReader", page_icon="📖", layout="wide")

CALIBRATION_TEXT = (
    "Reading on a screen is easier when the page fits the reader. Some people prefer small text and plenty of "
    "content at once, while others need larger letters and shorter passages. By measuring how quickly you read "
    "this short paragraph and how comfortable it felt, the application can choose a layout that suits you, "
    "and you can always change it yourself."
)
CAL_WORDS = len(CALIBRATION_TEXT.split())
PERSONAS = {
    "None (use my own measurements)": None,
    "Fast, comfortable reader": dict(wpm=300, comfort=5, zoom=0, minutes=5),
    "Tired reader (long session)": dict(wpm=190, comfort=3, zoom=1, minutes=45),
    "Low-vision reader (zooms a lot)": dict(wpm=130, comfort=2, zoom=4, minutes=15),
}


@st.cache_resource
def load_model():
    path = "model/support_level_model.joblib"
    try:
        return joblib.load(path)
    except Exception:  # missing file or a scikit-learn version mismatch on the host: retrain (takes seconds)
        import train_model
        train_model.main()
        return joblib.load(path)


@st.cache_data
def load_samples():
    with open("data/samples.json", encoding="utf-8") as fh:
        return json.load(fh)


model = load_model()
samples = load_samples()
ss = st.session_state
ss.setdefault("start", time.time())
ss.setdefault("read_start", None)
ss.setdefault("wpm", 220.0)
ss.setdefault("measured", False)
ss.setdefault("zoom_requests", 0)
ss.setdefault("manual_offset", 0)
ss.setdefault("log", [])
ss.setdefault("last_level", None)
ss.setdefault("bias", 0)

# ---------------- Sidebar: signals + controls ----------------
with st.sidebar:
    st.header("1. Control")
    control = st.radio("Who decides the layout?",
                       ["Adaptive (AI decides)", "Adaptable (I decide)", "Static (no changes)"], index=0)
    manual_level = None
    if control.startswith("Adaptable"):
        manual_level = st.select_slider("Support level", options=[0, 1, 2], value=0,
                                        format_func=lambda i: LEVEL_NAMES[i])

    st.header("2. Calibrate (10 seconds)")
    st.caption("Click Start, read the paragraph, then click Done. Your speed becomes one input.")
    st.write(CALIBRATION_TEXT)
    c1, c2 = st.columns(2)
    if c1.button("Start"):
        ss.read_start = time.time()
    if c2.button("Done") and ss.read_start:
        secs = max(time.time() - ss.read_start, 3.0)
        ss.wpm = round(min(max(CAL_WORDS / (secs / 60), 60), 450), 1)
        ss.measured = True
        ss.read_start = None
    st.caption(f"Measured speed: **{ss.wpm:.0f} wpm**" if ss.measured else "Not measured yet (default 220 wpm).")
    comfort = st.slider("How comfortable was it to read? (1 = hard, 5 = easy)", 1, 5, 4)

    st.header("3. Demo personas")
    persona_name = st.selectbox("Simulate a reader (for testing/screenshots)", list(PERSONAS))
    persona = PERSONAS[persona_name]

    st.header("4. Content")
    choice = st.selectbox("Choose a text", list(samples) + ["Paste my own text"])
    custom = st.text_area("Your text", height=120) if choice == "Paste my own text" else ""
    night = st.checkbox("Simulate night time")  # CHANGE 3

# ---------------- Features -> model -> profile ----------------
if persona:
    wpm, comfort_v, zoom, minutes = persona["wpm"], persona["comfort"], persona["zoom"], persona["minutes"]
else:
    wpm, comfort_v, zoom = ss.wpm, comfort, ss.zoom_requests
    minutes = (time.time() - ss.start) / 60
row = feature_row(wpm, comfort_v, zoom, minutes)
ai_level, probs = predict_level(model, row)

if control.startswith("Adaptive"):
    level = min(2, max(0, ai_level + ss.bias))  # CHANGE 1: AI choice + your personal correction
elif control.startswith("Adaptable"):
    level = manual_level
else:
    level = 0
p = dict(PROFILES[level])
p["font_px"] = max(14, p["font_px"] + 2 * ss.manual_offset)

if control.startswith("Adaptive") and ss.last_level != level:
    ss.log.append(dict(time=datetime.now().strftime("%H:%M:%S"), wpm=round(wpm), comfort=comfort_v,
                       zoom_requests=zoom, minutes=round(minutes, 1), level=LEVEL_NAMES[level],
                       font_px=p["font_px"], mode=p["mode"], theme=p["theme"]))
    ss.last_level = level

# ---------------- Styling (this is the adaptive part the user sees) ----------------
bg, fg = ("#0b0b0b", "#ffe66b") if p["theme"] == "contrast" else ("#ffffff", "#1b1b1b")
# ---- CHANGE 3: time-of-day theme ----
hour = 22 if night else datetime.now().hour
if control.startswith("Adaptive") and p["theme"] == "light" and (hour >= 20 or hour < 6):
    bg, fg = "#1e1e1e", "#e8e8e8"
st.markdown(f"""
<style>
.reader {{ background:{bg}; color:{fg}; font-size:{p['font_px']}px; line-height:{p['line_height']};
          max-width:{p['width_ch']}ch; padding:1.2rem 1.6rem; border-radius:10px; border:1px solid #888; }}
.reader p {{ margin: 0 0 1.1em 0; }}
.reader li {{ margin-bottom: .6em; }}
</style>
""", unsafe_allow_html=True)

# ---------------- Main area ----------------
st.title("📖 AdaptiveReader")
st.caption("An AI-assisted adaptive user interface: it infers how much reading support you need, changes the "
           "page, tells you why, and lets you override it.")

text = custom.strip() if choice == "Paste my own text" and custom.strip() else samples.get(choice, "")
if not text:
    st.info("Paste some text in the sidebar to begin.")
    st.stop()

# ---- CHANGE 2: content-aware adaptation (hard text + needs support -> key points) ----
if control.startswith("Adaptive") and level == 1 and flesch_reading_ease(text) < 35:
    p["mode"] = "summary"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Support level", LEVEL_NAMES[level], help="Chosen by the model in Adaptive mode.")
m2.metric("Font size", f"{p['font_px']} px")
shown_text = text
body_html = ""
if p["mode"] == "full":
    body_html = "".join(f"<p>{para}</p>" for para in text.split("\n") if para.strip())
elif p["mode"] == "chunked":
    body_html = "".join(f"<p>{c}</p>" for c in chunk_sentences(text, 2))
else:
    keys = summarize(text, ratio=0.4)
    shown_text = " ".join(keys)
    body_html = "<p><b>Key points</b></p><ul>" + "".join(f"<li>{k}</li>" for k in keys) + "</ul>"
m3.metric("Words shown", f"{len(shown_text.split())} / {len(text.split())}")
m4.metric("Reading ease (Flesch)", f"{flesch_reading_ease(shown_text)}",
          delta=f"{flesch_reading_ease(shown_text) - flesch_reading_ease(text):+.1f} vs original")

b1, b2, b3 = st.columns([1, 1, 6])
if b1.button("A−"):
    ss.manual_offset -= 1
    st.rerun()
if b2.button("A+"):
    ss.manual_offset += 1
    ss.zoom_requests += 1  # asking for bigger text is itself a signal the model uses
    st.rerun()

# ---- CHANGE 1: personal correction buttons ----
f1, f2 = st.columns(2)
if f1.button("😕 Too much help"):
    ss.bias -= 1
    st.rerun()
if f2.button("🔍 I need more help"):
    ss.bias += 1
    st.rerun()
st.caption(f"Your personal correction to the AI: {ss.bias:+d}")

st.markdown(f"<div class='reader'>{body_html}</div>", unsafe_allow_html=True)
# ---- CHANGE 4: read-aloud button (browser speech, nothing to install) ----
speech_text = json.dumps(shown_text).replace("</", "<\\/")
read_aloud_html = (
    "<button id='b' style='font-size:18px;padding:6px 14px'>🔊 Read aloud</button>"
    "<script>document.getElementById('b').onclick=function(){speechSynthesis.cancel();"
    f"speechSynthesis.speak(new SpeechSynthesisUtterance({speech_text}));}};</script>"
)
if hasattr(st, "iframe"):  # newer Streamlit
    st.iframe(read_aloud_html, height=60)
else:
    components.html(read_aloud_html, height=60)
if p["mode"] == "summary":
    with st.expander("Show the full original text (you are always in control)"):
        st.write(text)

# ---------------- Transparency ----------------
with st.expander("Why did the layout change? (explanation)", expanded=True):
    st.write(f"**Inputs the model saw:** speed {wpm:.0f} wpm · comfort {comfort_v}/5 · text-size requests {zoom} · "
             f"{minutes:.0f} min in session")
    st.write("**Model confidence by level:**")
    st.bar_chart(pd.Series({LEVEL_NAMES[k]: v for k, v in probs.items()}))
    contrib = explain_contributions(model, row)
    st.write(f"**What pushed the model toward “{LEVEL_NAMES[ai_level]}”** (positive = pushed toward it):")
    st.bar_chart(pd.Series(contrib))
    if control.startswith("Adaptive"):
        st.caption("Adaptive mode: the model chooses. Switch to “Adaptable” or “Static” in the sidebar at any time.")
    else:
        st.caption(f"The model would have chosen “{LEVEL_NAMES[ai_level]}”, but you are in control.")

with st.expander("Adaptation log (evidence for your report)"):
    if ss.log:
        df = pd.DataFrame(ss.log)
        st.dataframe(df)
        st.download_button("Download log (CSV)", df.to_csv(index=False), "adaptation_log.csv", "text/csv")
    else:
        st.write("No adaptations yet. Change a persona or move the comfort slider.")

with st.expander("About and limitations"):
    st.write("The model is trained on synthetic data produced from a documented policy (see README), so it shows "
             "the adaptive pipeline, not clinically validated personalisation. The calibration paragraph measures "
             "reading speed only roughly.")