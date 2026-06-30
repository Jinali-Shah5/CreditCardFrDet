"""
Credit Card Fraud Detection — Streamlit App
============================================
Loads the pre-trained XGBoost model and scores transactions.

Deployment notes:
- Needs `fraud_xgb_model.pkl` in the repo (produced by train_and_export.py).
- Uses `demo_transactions.csv` for the built-in demo (also produced by
  train_and_export.py). These rows are ALREADY scaled, so they line up
  with how the model was trained.
- Does NOT need the full `creditcard.csv` — that file is only used at
  training time and is too large for GitHub.

Run locally:   streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)

MODEL_PATH = "fraud_xgb_model.pkl"
DEMO_PATH = "demo_transactions.csv"

# ----------------------------------------------------------------------
# Loaders (cached so they only run once)
# ----------------------------------------------------------------------
@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data
def load_demo(path: str):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


model = load_model(MODEL_PATH)
demo_df = load_demo(DEMO_PATH)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("💳 Credit Card Fraud Detection")
st.caption(
    "XGBoost classifier trained on the anonymized Kaggle creditcard dataset "
    "(features V1–V28 are PCA components; Time and Amount are standardized)."
)

if model is None:
    st.error(
        f"Model file `{MODEL_PATH}` not found. Run `python train_and_export.py` "
        "to generate it, then make sure it's committed to the repo."
    )
    st.stop()

# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------
st.sidebar.header("⚙️ Controls")

source = st.sidebar.radio(
    "Transaction data source",
    ["Use built-in demo data", "Upload my own CSV"],
)

threshold = st.sidebar.slider(
    "Fraud decision threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="A transaction is flagged as fraud when its predicted probability "
    "is at or above this value. Lower it to catch more fraud at the cost "
    "of more false alarms.",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Uploaded files must use the same columns the model was trained on "
    "(Time, V1–V28, Amount) and should already be scaled the same way as "
    "the demo data."
)

# ----------------------------------------------------------------------
# Get the data
# ----------------------------------------------------------------------
df = None

if source == "Upload my own CSV":
    uploaded = st.file_uploader("Upload a transactions CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        st.info("Upload a CSV to score, or switch to the built-in demo data.")
        st.stop()
else:
    if demo_df is None:
        st.error(
            f"Demo file `{DEMO_PATH}` not found. Run `train_and_export.py` "
            "to generate it, or upload your own CSV instead."
        )
        st.stop()
    df = demo_df.copy()

# ----------------------------------------------------------------------
# Prepare features
# ----------------------------------------------------------------------
has_labels = "Class" in df.columns
y_true = df["Class"] if has_labels else None
X = df.drop(columns=["Class"]) if has_labels else df.copy()

# Align columns to what the model expects, if the model exposes them
expected = getattr(model, "feature_names_in_", None)
if expected is not None:
    missing = [c for c in expected if c not in X.columns]
    if missing:
        st.error(
            "Uploaded data is missing required columns: "
            + ", ".join(missing[:10])
            + (" ..." if len(missing) > 10 else "")
        )
        st.stop()
    X = X[list(expected)]  # exact order the model was trained on

# ----------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------
proba = model.predict_proba(X)[:, 1]
pred = (proba >= threshold).astype(int)

results = df.copy()
results["fraud_probability"] = proba
results["prediction"] = np.where(pred == 1, "FRAUD", "legit")

# ----------------------------------------------------------------------
# Summary metrics
# ----------------------------------------------------------------------
st.subheader("Summary")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions scored", f"{len(results):,}")
c2.metric("Flagged as fraud", f"{int(pred.sum()):,}")
c3.metric("Flag rate", f"{pred.mean() * 100:.2f}%")
c4.metric("Threshold", f"{threshold:.2f}")

# ----------------------------------------------------------------------
# Evaluation (only if true labels are present)
# ----------------------------------------------------------------------
if has_labels:
    st.subheader("Model performance on this data")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{precision_score(y_true, pred, zero_division=0):.3f}")
    m2.metric("Recall", f"{recall_score(y_true, pred, zero_division=0):.3f}")
    m3.metric("F1 score", f"{f1_score(y_true, pred, zero_division=0):.3f}")
    try:
        m4.metric("ROC-AUC", f"{roc_auc_score(y_true, proba):.3f}")
    except ValueError:
        m4.metric("ROC-AUC", "n/a")

    cm = confusion_matrix(y_true, pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: legit", "Actual: fraud"],
        columns=["Pred: legit", "Pred: fraud"],
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix**")
        st.dataframe(cm_df, use_container_width=True)
    with right:
        st.markdown("**Classification report**")
        report = classification_report(
            y_true, pred, output_dict=True, zero_division=0
        )
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

# ----------------------------------------------------------------------
# Probability distribution
# ----------------------------------------------------------------------
st.subheader("Predicted fraud probability distribution")
hist = (
    pd.cut(proba, bins=np.linspace(0, 1, 21))
    .value_counts()
    .sort_index()
)
hist.index = hist.index.astype(str)
st.bar_chart(hist)

# ----------------------------------------------------------------------
# Flagged transactions table
# ----------------------------------------------------------------------
st.subheader("Flagged transactions")
flagged = results[results["prediction"] == "FRAUD"].sort_values(
    "fraud_probability", ascending=False
)

if len(flagged) == 0:
    st.success("No transactions flagged as fraud at the current threshold.")
else:
    show_cols = ["fraud_probability", "prediction"]
    if "Amount" in flagged.columns:
        show_cols = ["Amount"] + show_cols
    if has_labels:
        show_cols = show_cols + ["Class"]
    st.dataframe(
        flagged[show_cols].head(200).reset_index(drop=True),
        use_container_width=True,
    )

# ----------------------------------------------------------------------
# Download full scored results
# ----------------------------------------------------------------------
st.download_button(
    "⬇️ Download scored results (CSV)",
    data=results.to_csv(index=False).encode("utf-8"),
    file_name="scored_transactions.csv",
    mime="text/csv",
)