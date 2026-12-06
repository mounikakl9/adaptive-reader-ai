# AdaptiveReader: an AI-assisted adaptive user interface

A reading app whose interface adapts to the reader. A small machine-learning model infers a **support level**
(Standard / Supported / High support) from four signals, and the page changes accordingly: font size, line spacing,
line width, contrast theme, and how much text is shown (full text, chunked, or key-point summary).
Every change is **explained** and can be **overridden**.

Course: MSAI 631 B01, AI for Human-Computer Interaction (University of the Cumberlands)
GitHub URL: https://github.com/<your-username>/adaptive-reader-ai   <- replace after you create the repo
Live demo: <your Streamlit Community Cloud URL>   <- replace after deployment

## How it works
| Signal (input) | How it is obtained |
|---|---|
| Reading speed (wpm) | 10-second calibration paragraph (Start / Done buttons) |
| Comfort (1-5) | Slider after the calibration paragraph |
| Text-size requests | Counted each time the user presses A+ |
| Minutes active | Session timer (fatigue signal) |

`train_model.py` creates **synthetic** training data from a documented policy plus noise, trains a decision tree and a
logistic regression, and deploys the better one (logistic regression, ~85% held-out accuracy vs ~71% for the shallow
tree, which ignored the fatigue signal). `adapt.py` holds the adaptation policy, Flesch reading ease, an extractive
summariser, and the explanation function. `app.py` is the Streamlit interface.

Three modes demonstrate the adaptive / adaptable distinction: **Adaptive** (AI decides), **Adaptable** (user decides),
**Static**.

## Run locally
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python train_model.py           # creates model/ and docs/ (already included)
streamlit run app.py
python -m pytest -q             # 7 tests
```

## Limitations
- Training labels are synthetic, so accuracy shows the pipeline works, not that it is validated for real people.
- Reading-speed measurement is rough (one paragraph, one try).
- Tested by the author and simulated personas only; no formal user study.

## Sources and tools
- Streamlit (Streamlit Inc., open source) for the interface; scikit-learn (Pedregosa et al., 2011) for the models;
  pandas, NumPy, joblib, matplotlib for data handling and plots.
- Flesch (1948) Reading Ease formula, implemented in `adapt.py`.
- The sample texts in `data/samples.json` and all code were written for this project.
- AI disclosure: see AI_DISCLOSURE.md (code drafted with Claude; author ran, tested, deployed, and documented it).
