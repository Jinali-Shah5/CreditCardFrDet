"""
Train + export for the fraud detection app.
Run this ONCE before launching the Streamlit app:

    python train_and_export.py

Needs creditcard.csv in the same folder.
Produces:
    fraud_xgb_model.pkl     <- the model app.py loads
    demo_transactions.csv   <- a known-good file to upload in the demo
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb

# 1. Load
df = pd.read_csv("creditcard.csv")
print(df.shape)
print(df['Class'].value_counts())

# 2. Features / target
X = df.drop('Class', axis=1)
y = df['Class']

# 3. Scale Amount and Time (V1–V28 are already PCA-scaled)
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])
X['Time'] = scaler.fit_transform(X[['Time']])

# 4. Split (stratify keeps the fraud ratio in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Imbalance weight
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print("scale_pos_weight:", scale_pos_weight)

# 6. Train
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    eval_metric='aucpr',
    random_state=42
)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# 8. Save the model the app loads
joblib.dump(model, "fraud_xgb_model.pkl")
print("Saved fraud_xgb_model.pkl")

# 9. Export a demo CSV (already-scaled test rows, so it lines up with the app)
demo = X_test.copy()
demo["Class"] = y_test.values
demo.to_csv("demo_transactions.csv", index=False)
print("Saved demo_transactions.csv")