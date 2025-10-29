import io
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder, label_binarize

from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Plant Growth Classification", layout="wide")

# ---- Styles ----
st.markdown(
    """
    <style>
    .title {
        font-size: 42px; font-weight: 800; margin-bottom: 0.25rem;
        background: linear-gradient(90deg,#22c1c3,#fdbb2d); -webkit-background-clip: text; color: transparent;
    }
    .subtitle { color: #666; margin-top: 0; }
    .metric-card { padding: 1rem; border-radius: 12px; background: #0e1117; border: 1px solid #2a2a2a; }
    .small { color:#9aa0a6; font-size: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="title">Plant Growth Data — Classifier Comparison</div>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload your dataset and compare SVM, MLP, Random Forest, Naïve Bayes, and Decision Tree.</p>', unsafe_allow_html=True)

# ---- Sidebar: Data input ----
st.sidebar.header("1) Load dataset")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
path_text = st.sidebar.text_input("...or provide a CSV file path", value="")

@st.cache_data(show_spinner=False)
def load_csv(uploaded_file, path_provided: str) -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if path_provided:
        # Normalize Windows path quirks
        p = path_provided.strip().strip('"').strip("'")
        return pd.read_csv(p)
    return pd.DataFrame()

df = load_csv(uploaded, path_text)

if df.empty:
    with st.expander("Sample guidance"):
        st.write(
            """
            - Use the uploader, or paste your CSV path. On Windows, wrap paths with quotes if they contain spaces or special characters.
            - Example target column: `growth_stage` or `stage` representing plant growth milestone.
            - Example features: soil_type, sunlight_hours, water_frequency, fertilizer_type, temperature, humidity, etc.
            """
        )
else:
    st.success(f"Loaded dataset with shape {df.shape}")

# ---- Sidebar: Settings ----
st.sidebar.header("2) Configure")
if not df.empty:
    default_target = None
    for candidate in ["growth_stage", "stage", "label", "target", "class"]:
        if candidate in df.columns:
            default_target = candidate
            break

    target_col = st.sidebar.selectbox(
        "Target column (growth milestone / stage)",
        options=list(df.columns),
        index=(list(df.columns).index(default_target) if default_target in df.columns else 0),
    )

    test_size = st.sidebar.slider("Test size", min_value=0.1, max_value=0.4, step=0.05, value=0.2)
    random_state = st.sidebar.number_input("Random state", value=42, step=1)

    clf_choices = st.sidebar.multiselect(
        "Classifiers",
        options=["SVM", "MLP", "Random Forest", "Naive Bayes", "Decision Tree"],
        default=["SVM", "Random Forest", "Decision Tree"],
    )

    run_btn = st.sidebar.button("Run comparison", type="primary")
else:
    target_col = None
    run_btn = False

# ---- Utilities ----
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    categorical_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_tf, numeric_cols),
            ("cat", categorical_tf, categorical_cols),
        ]
    )
    return pre


def get_classifiers(random_state: int) -> Dict[str, object]:
    return {
        "SVM": SVC(probability=True, random_state=random_state),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=random_state),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
    }


def evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
    selected: List[str],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    # Clean target
    y = y.astype(str).fillna("Unknown")
    # Encode labels for metrics consistency
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )

    pre = build_preprocessor(X)

    models = get_classifiers(random_state)
    results = []
    curves: Dict[str, Dict[str, np.ndarray]] = {}

    classes = np.unique(y_enc)
    y_test_bin = label_binarize(y_test, classes=classes)

    for name in selected:
        clf = models[name]
        pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # Probabilities/decision_function for ROC
        y_score = None
        try:
            if hasattr(pipe.named_steps["clf"], "predict_proba"):
                y_score = pipe.predict_proba(X_test)
            elif hasattr(pipe.named_steps["clf"], "decision_function"):
                scores = pipe.decision_function(X_test)
                # Convert to probabilities-like for multi-class handling
                if scores.ndim == 1:
                    scores = np.vstack([-scores, scores]).T
                y_score = scores
        except Exception:
            y_score = None

        auc_macro = None
        fpr_dict = {}
        tpr_dict = {}
        auc_dict = {}
        if y_score is not None and y_score.shape[1] == len(classes):
            try:
                auc_macro = roc_auc_score(y_test_bin, y_score, average="macro", multi_class="ovr")
                for i, cls in enumerate(classes):
                    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                    fpr_dict[i] = fpr
                    tpr_dict[i] = tpr
                    try:
                        auc_dict[i] = roc_auc_score(y_test_bin[:, i], y_score[:, i])
                    except Exception:
                        auc_dict[i] = np.nan
            except Exception:
                auc_macro = None

        cm = confusion_matrix(y_test, y_pred, labels=classes)

        results.append({
            "Classifier": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "ROC AUC (macro)": auc_macro if auc_macro is not None else np.nan,
        })

        curves[name] = {
            "classes": classes,
            "fpr": fpr_dict,
            "tpr": tpr_dict,
            "auc": auc_dict,
            "cm": cm,
            "labels": le.inverse_transform(classes),
            "report": classification_report(y_test, y_pred, target_names=le.inverse_transform(classes), output_dict=False),
        }

    metrics_df = pd.DataFrame(results).sort_values(by=["F1", "Accuracy"], ascending=False)
    return metrics_df, curves

# ---- Main run ----
if run_btn and not df.empty and target_col:
    with st.spinner("Training models and evaluating..."):
        X = df.drop(columns=[target_col])
        y = df[target_col]
        metrics_df, curves = evaluate_models(
            X=X, y=y, test_size=test_size, random_state=random_state, selected=clf_choices
        )

    # Metrics table
    st.subheader("Overall metrics")
    st.dataframe(
        metrics_df.style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "ROC AUC (macro)": "{:.3f}"}),
        use_container_width=True,
    )

    # Bar chart
    st.subheader("Metric comparison")
    mlong = metrics_df.melt(id_vars=["Classifier"], value_vars=["Accuracy", "Precision", "Recall", "F1"],
                            var_name="Metric", value_name="Score")
    fig_bar = px.bar(mlong, x="Classifier", y="Score", color="Metric", barmode="group",
                     text=mlong["Score"].round(3), color_discrete_sequence=px.colors.qualitative.Set2)
    fig_bar.update_traces(textposition="outside", cliponaxis=False)
    fig_bar.update_layout(yaxis=dict(range=[0, 1]))
    st.plotly_chart(fig_bar, use_container_width=True)

    # Per-classifier details
    st.subheader("Per-classifier details")
    for name in clf_choices:
        detail = curves[name]
        cols = st.columns(2)

        # Confusion Matrix
        with cols[0]:
            cm = detail["cm"]
            labels = detail["labels"]
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale="Blues",
                hovertemplate="Pred: %{x}<br>True: %{y}<br>Count: %{z}<extra></extra>",
            ))
            fig_cm.update_layout(title=f"{name} — Confusion Matrix", xaxis_title="Predicted", yaxis_title="True")
            st.plotly_chart(fig_cm, use_container_width=True)

        # ROC Curves
        with cols[1]:
            if detail["fpr"] and detail["tpr"]:
                fig_roc = go.Figure()
                for i, lbl in enumerate(detail["labels"]):
                    fpr = detail["fpr"].get(i)
                    tpr = detail["tpr"].get(i)
                    if fpr is None or tpr is None:
                        continue
                    auc_val = detail["auc"].get(i, np.nan)
                    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{lbl} (AUC={auc_val:.2f})"))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="#999")))
                fig_roc.update_layout(title=f"{name} — ROC Curves (OvR)", xaxis_title="FPR", yaxis_title="TPR", yaxis=dict(scaleanchor=None, scaleratio=None))
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.info(f"{name}: ROC not available (classifier did not provide scores)")

        with st.expander(f"{name} — Classification report"):
            st.text(detail["report"]) 

# ---- Footer ----
st.markdown("""
<div class="small">Tip: If your Windows path looks unusual (e.g., contains backticks or parentheses), prefer using the file uploader above.</div>
""", unsafe_allow_html=True)
