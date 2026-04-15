# -*- coding: utf-8 -*-


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files
uploaded = files.upload()

import pandas as pd
df = pd.read_csv("insurance_claims.csv")
df.head()

df.replace('?', np.nan, inplace=True)
df.replace([np.inf, -np.inf], np.nan, inplace=True)

df['claim_to_premium_ratio'] = df['total_claim_amount'] / (df['policy_annual_premium'] + 1)

df['late_night_flag'] = df['incident_hour_of_the_day'].apply(lambda x: 1 if (x >= 23 or x <= 5) else 0)

df['policy_bind_date'] = pd.to_datetime(df['policy_bind_date'])
df['incident_date'] = pd.to_datetime(df['incident_date'])
df['days_to_incident'] = (df['incident_date'] - df['policy_bind_date']).dt.days
EARLY_CLAIM_DAYS = 30
df['early_claim_flag'] = (df['days_to_incident'] <= EARLY_CLAIM_DAYS).astype(int)

df['vehicle_claim_ratio'] = df['vehicle_claim'] / (df['total_claim_amount'] + 1)
df['injury_claim_ratio'] = df['injury_claim'] / (df['total_claim_amount'] + 1)

df['is_weekend'] = df['incident_date'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)

df.drop([
    'policy_bind_date',
    'incident_date'
], axis=1, inplace=True)

# Encode target safely
df['fraud_reported'] = df['fraud_reported'].map({'Y': 1, 'N': 0})
df = df.dropna(subset=['fraud_reported'])  # remove rows with missing target

# Fill missing values (numeric → median, categorical → mode)
from pandas.api.types import is_numeric_dtype

for col in df.columns:
    if is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        if df[col].mode().empty:
            df[col] = df[col].fillna('Unknown')
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

# One-hot encode categoricals
df = pd.get_dummies(df, drop_first=True)

# Define X and y
X = df.drop('fraud_reported', axis=1)
y = df['fraud_reported']

# Final NaN & inf safety check (important before model training)
X = X.replace([np.inf, -np.inf], np.nan)
for col in X.columns:
    if X[col].isna().any():
        X[col] = X[col].fillna(X[col].median())

# Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

feature_cols = X_train.columns.tolist()

print("✅ Data cleaned and split successfully (No SMOTE)")

import numpy as np

# Replace inf with NaN
X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Fill NaNs column-wise
for col in X_train.columns:
    # If column is completely NaN in train, fill with 0
    if X_train[col].isna().all():
        X_train[col] = X_train[col].fillna(0)
        X_test[col] = X_test[col].fillna(0)
    else:
        median_val = X_train[col].median()
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

print("NaNs in X_train:", X_train.isna().sum().sum())
print("NaNs in X_test:", X_test.isna().sum().sum())

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

lr = LogisticRegression(max_iter=2000, random_state=42)
rf = RandomForestClassifier(random_state=42)
lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    scale_pos_weight=pos_weight,
    random_state=42,
    n_jobs=-1
)
xgb.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)
y_pred_xgb = xgb.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("XGBoost Accuracy:", accuracy_score(y_test, y_pred_xgb))

print("Random Forest Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("XGBoost Confusion Matrix:\n", confusion_matrix(y_test, y_pred_xgb))

sample = X_test[0:1]
prediction1 = rf.predict(sample)
prediction2 = xgb.predict(sample)
print("Prediction1:", prediction1)
print("Prediction2:",prediction2)

from sklearn.metrics import accuracy_score

models = {'Logistic Regression': lr,
          'Random Forest': rf,
          'XGBoost': xgb}

for name, model in models.items():
    y_pred = model.predict(X_test)
    print(name, "Accuracy:", accuracy_score(y_test, y_pred))

from sklearn.metrics import roc_curve, roc_auc_score

plt.figure()

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.2f}")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

y_prob_xgb = xgb.predict_proba(X_test)[:, 1]
BUSINESS_THRESHOLD = 0.65
y_pred_business = (y_prob_xgb >= BUSINESS_THRESHOLD).astype(int)

def map_risk(prob):
    if prob >= 0.7:
        return "HIGH"
    elif prob >= BUSINESS_THRESHOLD:
        return "MEDIUM"
    else:
        return "LOW"

risk_levels = [map_risk(p) for p in y_prob_xgb]

print("Sample Probabilities:", y_prob_xgb[:5])
print("Sample Risk Levels:", risk_levels[:5])

from sklearn.metrics import roc_auc_score, classification_report

print("ROC-AUC:", roc_auc_score(y_test, y_prob_xgb))
print(classification_report(y_test, y_pred_business))

importances = xgb.feature_importances_
indices = np.argsort(importances)[-10:]

plt.figure()
plt.barh(range(len(indices)), importances[indices])
plt.yticks(range(len(indices)), X.columns[indices])
plt.title("Top 10 Important Features (XGBoost)")
plt.show()

from sklearn.metrics import confusion_matrix

y_pred = rf.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.show()

from sklearn.metrics import confusion_matrix

y_pred = xgb.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.show()

import joblib

joblib.dump(xgb, "xgb_fraud_model.pkl")
joblib.dump(feature_cols, "model_features.pkl")

print(joblib.dump(xgb, "xgb_fraud_model.pkl"))
print(joblib.dump(feature_cols, "model_features.pkl"))

# Example: new single claim
new_df = pd.DataFrame([{
    'total_claim_amount': 45000,
    'policy_annual_premium': 1200,
    'incident_hour_of_the_day': 2,
    'incident_date': '2024-01-15',
    'policy_bind_date': '2023-12-20',
    'vehicle_claim': 30000,
    'injury_claim': 12000,
    'policy_state': 'CA',
    'incident_severity': 'Major Damage',
    'age': 35,
    'months_as_customer': 4,
    'police_report_available': 'NO'
}])

# Apply SAME feature engineering here (your block)
EARLY_CLAIM_DAYS = 30

new_df['claim_to_premium_ratio'] = new_df['total_claim_amount'] / (new_df['policy_annual_premium'] + 1)
new_df['late_night_flag'] = new_df['incident_hour_of_the_day'].apply(lambda x: 1 if (x >= 23 or x <= 5) else 0)

new_df['policy_bind_date'] = pd.to_datetime(new_df['policy_bind_date'])
new_df['incident_date'] = pd.to_datetime(new_df['incident_date'])
new_df['days_to_incident'] = (new_df['incident_date'] - new_df['policy_bind_date']).dt.days
new_df['early_claim_flag'] = (new_df['days_to_incident'] <= EARLY_CLAIM_DAYS).astype(int)

new_df['vehicle_claim_ratio'] = new_df['vehicle_claim'] / (new_df['total_claim_amount'] + 1)
new_df['injury_claim_ratio'] = new_df['injury_claim'] / (new_df['total_claim_amount'] + 1)
new_df['is_weekend'] = new_df['incident_date'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)

# Align columns
new_df = pd.get_dummies(new_df)
new_df = new_df.reindex(columns=feature_cols, fill_value=0)

prob = xgb.predict_proba(new_df)[:, 1]
print("Fraud Probability:", prob[0])

from google.colab import files
files.download("xgb_fraud_model.pkl")
files.download("model_features.pkl")

from google.colab import files
files.download("model_features.pkl")

import joblib

joblib.dump(xgb, "xgb_fraud_model.pkl")
joblib.dump(feature_cols, "model_features.pkl")

print("Files saved!")

import os
print(os.path.getsize("xgb_fraud_model.pkl"))
print(os.path.getsize("model_features.pkl"))

!pip install streamlit

# Commented out IPython magic to ensure Python compatibility.
# %%writefile app.py
# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import time
# 
# # ---------- Load Model & Data ----------
# model = joblib.load("xgb_fraud_model.pkl")
# feature_cols = joblib.load("model_features.pkl")
# hist_df = pd.read_csv("insurance_claims.csv")
# 
# BUSINESS_THRESHOLD = 0.65
# 
# # ---------- Styling ----------
# st.markdown("""
# <style>
# .stApp {
#     background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
# }
# 
# label, .stMarkdown, .stTextInput label, .stSlider label, .stNumberInput label, .stSelectbox label {
#     color: white !important;
#     font-weight: 600;
# }
# 
# h1, h2, h3 {
#     color: white !important;
# }
# 
# .stButton>button {
#     background-color: #ff4b4b;
#     color: white;
#     border-radius: 12px;
#     padding: 10px 20px;
#     font-weight: bold;
# }
# 
# .stButton>button:hover {
#     background-color: #ff2b2b;
# }
# 
# .explain-box {
#     background: rgba(0,0,0,0.4);
#     padding: 16px;
#     border-radius: 12px;
#     color: white;
#     margin-top: 10px;
#     box-shadow: 0px 4px 12px rgba(0,0,0,0.3);
# }
# 
# .risk-high { border-left: 6px solid #ef4444; padding-left: 10px; }
# .risk-medium { border-left: 6px solid #f59e0b; padding-left: 10px; }
# .risk-low { border-left: 6px solid #10b981; padding-left: 10px; }
# </style>
# """, unsafe_allow_html=True)
# 
# # ---------- Utils ----------
# def map_risk(prob):
#     if prob >= 0.8:
#         return "HIGH"
#     elif prob >= BUSINESS_THRESHOLD:
#         return "MEDIUM"
#     else:
#         return "LOW"
# 
# def rule_explain(claim_to_premium_ratio, late_night_flag, vehicle_claim_ratio, injury_claim_ratio):
#     reasons = []
#     if claim_to_premium_ratio > 10:
#         reasons.append("High claim amount compared to premium.")
#     if late_night_flag == 1:
#         reasons.append("Incident occurred during late-night hours.")
#     if vehicle_claim_ratio > 0.7:
#         reasons.append("Vehicle claim dominates total claim.")
#     if injury_claim_ratio > 0.5:
#         reasons.append("High injury claim proportion.")
#     if not reasons:
#         reasons.append("Claim pattern appears normal.")
#     return reasons
# 
# # ---------- Session ----------
# if "page" not in st.session_state:
#     st.session_state.page = "welcome"
# 
# # ---------- Welcome ----------
# if st.session_state.page == "welcome":
#     st.markdown("<h1 style='text-align:center'>🚨 FraudSentinels</h1>", unsafe_allow_html=True)
#     st.markdown("<h3 style='text-align:center;color:#9ddcff'>AI-Powered Insurance Fraud Detection Platform</h3>", unsafe_allow_html=True)
# 
#     col1, col2 = st.columns(2)
#     with col1:
#         if st.button("🧑‍💻 Analyst Login"):
#             st.session_state.page = "analyst"
#     with col2:
#         if st.button("🧑‍💼 Manager Login"):
#             st.session_state.page = "manager"
# 
# # ---------- Analyst ----------
# elif st.session_state.page == "analyst":
#     st.markdown("<h2>🧑‍💻 Analyst Investigation</h2>", unsafe_allow_html=True)
#     if st.button("⬅ Back"):
#         st.session_state.page = "welcome"
# 
#     total_claim_amount = st.slider("Total Claim Amount", 0, 200000, 30000)
#     policy_annual_premium = st.slider("Annual Premium", 100, 50000, 1200)
#     incident_hour = st.slider("Incident Hour (0–23)", 0, 23, 2)
#     vehicle_claim = st.slider("Vehicle Claim Amount", 0, 200000, 20000)
#     injury_claim = st.slider("Injury Claim Amount", 0, 200000, 5000)
# 
#     claim_to_premium_ratio = total_claim_amount / (policy_annual_premium + 1)
#     late_night_flag = 1 if (incident_hour >= 23 or incident_hour <= 5) else 0
#     vehicle_claim_ratio = vehicle_claim / (total_claim_amount + 1)
#     injury_claim_ratio = injury_claim / (total_claim_amount + 1)
# 
#     if st.button("🔍 Predict Fraud"):
#         new_df = pd.DataFrame([{
#             "total_claim_amount": total_claim_amount,
#             "policy_annual_premium": policy_annual_premium,
#             "incident_hour_of_the_day": incident_hour,
#             "vehicle_claim": vehicle_claim,
#             "injury_claim": injury_claim,
#             "claim_to_premium_ratio": claim_to_premium_ratio,
#             "late_night_flag": late_night_flag,
#             "vehicle_claim_ratio": vehicle_claim_ratio,
#             "injury_claim_ratio": injury_claim_ratio
#         }])
# 
#         new_df = pd.get_dummies(new_df)
#         new_df = new_df.reindex(columns=feature_cols, fill_value=0)
# 
#         prob = model.predict_proba(new_df)[:, 1][0]
#         risk = map_risk(prob)
# 
#         st.markdown("<h3 style='color:#9ddcff'>📈 Live Fraud Probability</h3>", unsafe_allow_html=True)
# 
#         progress_bar = st.progress(0)
#         progress_text = st.empty()
#         final_percent = int(prob * 100)
# 
#         for i in range(final_percent + 1):
#             progress_bar.progress(i)
#             progress_text.markdown(f"<h2 style='color:#38bdf8'>{i}%</h2>", unsafe_allow_html=True)
#             time.sleep(0.01)
# 
#         st.markdown(f"<h3 style='color:#38bdf8'>Final Fraud Probability: {prob*100:.2f}%</h3>", unsafe_allow_html=True)
# 
#         if risk == "HIGH":
#             st.markdown(f"<div class='explain-box risk-high'>🔴 Risk Level: HIGH</div>", unsafe_allow_html=True)
#         elif risk == "MEDIUM":
#             st.markdown(f"<div class='explain-box risk-medium'>🟡 Risk Level: MEDIUM</div>", unsafe_allow_html=True)
#         else:
#             st.markdown(f"<div class='explain-box risk-low'>🟢 Risk Level: LOW</div>", unsafe_allow_html=True)
# 
#         st.markdown("<h3>🧠 Explanation</h3>", unsafe_allow_html=True)
#         reasons = rule_explain(claim_to_premium_ratio, late_night_flag, vehicle_claim_ratio, injury_claim_ratio)
# 
#         reason_html = "".join([f"<li style='color:white'>{r}</li>" for r in reasons])
#         st.markdown(f"<div class='explain-box'><ul>{reason_html}</ul></div>", unsafe_allow_html=True)
# 
# # ---------- Manager ----------
# elif st.session_state.page == "manager":
#     st.markdown("<h2>🧑‍💼 Manager Dashboard</h2>", unsafe_allow_html=True)
#     if st.button("⬅ Back"):
#         st.session_state.page = "welcome"
# 
#     avg_fraud = hist_df[hist_df["fraud_reported"] == "Y"]["total_claim_amount"].mean()
#     avg_genuine = hist_df[hist_df["fraud_reported"] == "N"]["total_claim_amount"].mean()
# 
#     current_claim = st.slider("Simulate Current Claim Amount", 0, 200000, 50000)
# 
#     chart_df = pd.DataFrame({
#         "Type": ["Avg Genuine", "Avg Fraud", "Current Claim"],
#         "Amount": [avg_genuine, avg_fraud, current_claim]
#     })
# 
#     st.subheader("📊 Claim Comparison")
#     st.bar_chart(chart_df.set_index("Type"))
#     st.info("Compare current claim against historical fraud vs genuine averages.")
#

!pip install streamlit pyngrok

!pkill -f streamlit

!streamlit run app.py --server.port 8501 &>/content/logs.txt &

!cat /content/logs.txt

from pyngrok import ngrok
ngrok.kill()
ngrok.set_auth_token("39kP8lk1cls7lASO8jkAnYC3Fml_3orYXuiTy62GBRRY4Cm1")
public_url = ngrok.connect(8501)
print("Public URL:", public_url)