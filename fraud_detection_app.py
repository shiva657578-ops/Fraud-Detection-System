import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

from imblearn.over_sampling import SMOTE

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

import matplotlib.pyplot as plt

st.set_page_config(page_title="Fraud Detection System", layout="wide")

st.title("Credit Card Fraud Detection System (Industry Level)")

# ---------------- LOAD DATA ----------------
file = st.file_uploader("Upload CSV File", type=["csv"])

if file:
    df = pd.read_csv(file)
else:
    st.warning("Upload dataset to continue")
    st.stop()

st.subheader("Dataset Preview")
st.write(df.head())

# ---------------- CLEAN DATA ----------------
target = df.columns[-1]

df = df.dropna(subset=[target])
df[target] = pd.to_numeric(df[target], errors='coerce')
df = df.dropna(subset=[target])
df = df.reset_index(drop=True)

X = df.drop(columns=[target])
y = df[target]

st.subheader("Class Distribution")
st.bar_chart(y.value_counts())

# ---------------- TRAIN TEST SPLIT (IMPORTANT FIX) ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------- SCALING ----------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- SMOTE ONLY ON TRAIN ----------------
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

st.subheader("After SMOTE (Training Data Only)")
st.bar_chart(pd.Series(y_train_res).value_counts())

# ---------------- MODEL SELECTION ----------------
model_choice = st.selectbox(
    "Select Model",
    ["Logistic Regression", "Random Forest", "XGBoost"]
)

if model_choice == "Logistic Regression":
    model = LogisticRegression(max_iter=1000)

elif model_choice == "Random Forest":
    model = RandomForestClassifier(n_estimators=100, random_state=42)

else:
    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        eval_metric="logloss",
        use_label_encoder=False
    )

# ---------------- TRAIN ----------------
model.fit(X_train_res, y_train_res)

# ---------------- PREDICTION ----------------
y_pred = model.predict(X_test)

# ---------------- EVALUATION ----------------
st.subheader("Model Performance")

acc = accuracy_score(y_test, y_pred)
st.write("Accuracy:", acc)

st.text("Classification Report")
st.text(classification_report(y_test, y_pred))

# ---------------- CONFUSION MATRIX ----------------
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
ax.imshow(cm, cmap="Blues")

for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center")

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# ---------------- ROC CURVE ----------------
st.subheader("ROC-AUC Curve")

if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig2, ax2 = plt.subplots()
    ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax2.plot([0, 1], [0, 1], linestyle="--")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend()

    st.pyplot(fig2)

# ---------------- FEATURE IMPORTANCE ----------------
if model_choice in ["Random Forest", "XGBoost"]:
    st.subheader("Feature Importance")

    importance = model.feature_importances_
    feat_df = pd.DataFrame({
        "Feature": df.columns[:-1],
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    fig3, ax3 = plt.subplots()
    ax3.barh(feat_df["Feature"].head(10), feat_df["Importance"].head(10))
    ax3.invert_yaxis()

    st.pyplot(fig3)

# ---------------- REAL-TIME PREDICTION ----------------
st.subheader("Fraud Prediction")

input_data = []

for col in df.columns[:-1]:
    val = st.number_input(col, value=0.0)
    input_data.append(val)

if st.button("Predict Transaction"):
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    prob = model.predict_proba(input_scaled)[0][1]
    pred = 1 if prob > 0.5 else 0

    st.write("Fraud Probability:", round(prob, 4))

    if pred == 1:
        st.error("Fraud Transaction Detected")
    else:
        st.success("Normal Transaction")