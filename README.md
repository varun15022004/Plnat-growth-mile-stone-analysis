# Plant Growth Milestone Classification — Streamlit App

This project compares multiple classifiers (SVM, MLP, Random Forest, Naïve Bayes, Decision Tree) to predict plant growth milestones from environmental and management factors.

## Project structure
- `app.py` — Streamlit web app (runs on localhost)
- `requirements.txt` — Python dependencies
- `data/plant_growth_data.csv` — Sample dataset (your uploaded CSV)

## How to run (Windows / PowerShell)
1) Create and activate a virtual environment (optional but recommended):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
2) Install dependencies:
```powershell
python -m pip install -r requirements.txt
```
3) Start the app (will open at http://localhost:8501):
```powershell
python -m streamlit run app.py
```

## Using the app
- Upload your CSV in the sidebar or paste a path. If your path contains backticks or spaces, prefer the file uploader.
- Select the target column (e.g., `growth_stage`/`stage`).
- Choose classifiers and click "Run comparison".

## Outputs
- Metrics table: Accuracy, Precision, Recall, F1, ROC AUC (macro)
- Bar chart of metrics
- Confusion matrix and ROC curves per classifier
- Classification report per classifier

## Notes
- The app automatically handles numeric and categorical features (imputation, scaling, one-hot encoding).
- ROC curves require probability or decision scores; some models may not expose them for all settings.
