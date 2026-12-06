# Step-by-step guide (beginner friendly, about 2 hours)

1. Install: Python 3.10+ (python.org, tick "Add to PATH"), Git (git-scm.com), VS Code (optional). Check:
   `python --version` and `git --version` in a terminal.
2. Unzip adaptive-reader.zip to a folder, e.g. Documents\adaptive-reader. Open a terminal in that folder.
3. Create the environment and install:
   `python -m venv .venv`, then `.venv\Scripts\activate`, then `pip install -r requirements.txt`.
4. Train and test: `python train_model.py` then `python -m pytest -q`. SCREENSHOT both outputs.
5. Run: `streamlit run app.py` (opens http://localhost:8501). Walk through the checklist below and take screenshots.
6. GitHub: sign in at github.com, New repository, name `adaptive-reader-ai`, Private, no README. Then in the terminal:
   `git init`, `git add .`, `git commit -m "AdaptiveReader"`, `git branch -M main`,
   `git remote add origin https://github.com/<you>/adaptive-reader-ai.git`, `git push -u origin main`.
   Settings > Collaborators > add Dr. Dennis's GitHub username (read access). Edit README with your URL.
7. Deploy (free): share.streamlit.io, sign in with GitHub, New app, pick the repo, branch main, file `app.py`, Deploy.
   A private repo needs you to grant access when asked. Copy the app URL into README.md and the report.
8. Make the ZIP of the project folder (without .venv) and submit it with the report.
