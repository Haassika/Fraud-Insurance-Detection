import pandas as pd
import numpy as np
import joblib

def preprocess_claim(data: dict, feature_cols: list):
    """
    Applies the same feature engineering as the training script.
    """
    df = pd.DataFrame([data])
    
    # Pre-calculated Constants
    EARLY_CLAIM_DAYS = 30
    
    # Feature Engineering
    df['claim_to_premium_ratio'] = df['total_claim_amount'] / (df['policy_annual_premium'] + 1)
    df['late_night_flag'] = df['incident_hour_of_the_day'].apply(lambda x: 1 if (x >= 23 or x <= 5) else 0)
    
    # Date processing
    df['policy_bind_date'] = pd.to_datetime(df['policy_bind_date'])
    df['incident_date'] = pd.to_datetime(df['incident_date'])
    df['days_to_incident'] = (df['incident_date'] - df['policy_bind_date']).dt.days
    df['early_claim_flag'] = (df['days_to_incident'] <= EARLY_CLAIM_DAYS).astype(int)
    
    df['vehicle_claim_ratio'] = df['vehicle_claim'] / (df['total_claim_amount'] + 1)
    df['injury_claim_ratio'] = df['injury_claim'] / (df['total_claim_amount'] + 1)
    
    df['is_weekend'] = df['incident_date'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)
    
    # Drop original date columns as they were dropped in training
    df.drop(['policy_bind_date', 'incident_date'], axis=1, inplace=True)
    
    # Categorical Encoding
    # The training script used pd.get_dummies(df, drop_first=True)
    # We must align with the feature_cols saved during training
    df = pd.get_dummies(df)
    
    # Align columns
    df = df.reindex(columns=feature_cols, fill_value=0)
    
    return df

def get_risk_level(prob, threshold=0.65):
    if prob >= 0.8: # Using the logic from the app.py in original script
        return "HIGH"
    elif prob >= threshold:
        return "MEDIUM"
    else:
        return "LOW"
