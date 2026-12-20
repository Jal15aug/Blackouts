# Stage 2 Submission Checklist — Team: The Blackouts

**Deadline:** **22 December 2026, 23:59 IST** (Odisha Energy Innovation Hackathon 2027)  
**Portal:** Submit inside the **Stage 2 checkpoint** of your applicant portal.

---

## 1. Is a Running Streamlit Server Required on GitHub?
**NO.** Do **not** try to upload a running server to GitHub. GitHub stores only your **source code and documentation**. Reviewers run it locally with:
```powershell
pip install -r requirements.txt
streamlit run app.py
```
*(You also have `run_app.bat` for double-click launch on Windows.)*

---

## 2. What You MUST Submit in Stage 2 (Data Guide p. 12)

| # | Deliverable | Status | What to do |
|---|---|---|---|
| **1** | **Private GitHub repository link** *(code only — never data or models!)* | Ready locally | Run `scripts/check_repo_safe.py`, then push code-only to a **PRIVATE** GitHub repo. Never upload `statement_5/`, `outputs/`, `artifacts/`, `models/*.joblib`, `*.parquet`, or `*.csv`. |
| **2** | **Presentation deck (10 to 14 slides)** | Ready (`docs/presentation.html`) | Open `docs/presentation.html` in Chrome/Edge → press **`Ctrl+P`** → choose **Save as PDF** (Landscape, Background graphics **ON**, Margins **None**). Optionally add live screenshots from the app! |
| **3** | **Short technical note** | Ready (`docs/technical_note.md`) | Upload as Markdown or export to PDF (paste into Google Docs / Word / VS Code print-to-PDF). |
| **4** | **3-minute demo video** | Script ready (`docs/demo_script_3min.md`) | Launch `run_app.bat`, record `http://localhost:8501` following the timed script (2:55–3:00), upload link/file to portal. |
| **5** | *If requested by committee later:* **`<TeamID>_S5_predictions.csv`** | Exporter ready | Run `.venv\Scripts\python.exe scripts/export_submission.py --team-id YOUR_TEAM_ID`. Output already verified: **1,732 distinct keys**, **2 empty dates kept empty**. |

---

## 3. Exact Steps to Push Safely to a Private GitHub Repo

1. Run our automated safety check first:
   ```powershell
   .venv\Scripts\python.exe scripts/check_repo_safe.py
   ```
   Confirm it prints **`[PASS] Repository is clean`**.
2. Create a **PRIVATE** repository on GitHub (e.g., `odisha-solar-platform-the-blackouts`).
3. **Option A — Using Git** *(install Git first if not installed: `winget install Git.Git`)*:
   ```powershell
   git init
   git status   # DOUBLE-CHECK: statement_5/, artifacts/, outputs/, *.joblib must NOT appear!
   git add .
   git commit -m "Stage 2: Odisha Rooftop Solar Adoption Platform (The Blackouts)"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
4. **Option B — Without Git (GitHub web upload)**: upload ONLY the files listed as `[OK]` by `scripts/check_repo_safe.py`. Never drag the whole folder!
5. Share access with PanIIT only when requested via the portal.
6. **Data deletion rule (Data Guide p. 16):** Delete local `statement_5/` data and trained `.joblib` models when asked (by **31 January 2027** at the latest).
