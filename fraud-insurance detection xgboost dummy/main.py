from fastapi import FastAPI, Depends, HTTPException, Body
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
import joblib
import os
import datetime
from pydantic import BaseModel
from typing import List, Optional
import anthropic
from dotenv import load_dotenv

load_dotenv()
print("Loaded ANTHROPIC_API_KEY:", os.getenv("ANTHROPIC_API_KEY"))

import database
import utils

app = FastAPI(title="Insurance Fraud Detection System")

# Serve static files
# Create static directory if it doesn't exist
if not os.path.exists("static"):
    os.makedirs("static")

app.mount("/static", StaticFiles(directory="static"), name="static")

# Load Model and Features
MODEL_PATH = "xgb_fraud_model.pkl"
FEATURES_PATH = "model_features.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURES_PATH):
    raise RuntimeError(f"Model or features file missing at {MODEL_PATH} or {FEATURES_PATH}")

model = joblib.load(MODEL_PATH)
feature_cols = joblib.load(FEATURES_PATH)

# --- Pydantic Models ---
class LoginRequest(BaseModel):
    username: str
    password: str
    role: str # 'analyst' or 'manager'

class ClaimInput(BaseModel):
    claim_id: str
    claim_name: str
    analyst_name: str
    total_claim_amount: float
    policy_annual_premium: float
    incident_hour_of_the_day: int
    vehicle_claim: float
    injury_claim: float
    policy_bind_date: str # YYYY-MM-DD
    incident_date: str # YYYY-MM-DD
    policy_state: str
    incident_severity: str
    police_report_available: str
    # Add other fields as needed by the model
    age: Optional[int] = 30
    months_as_customer: Optional[int] = 12
    incident_description: Optional[str] = ""

class ClaimSubmission(ClaimInput):
    fraud_probability: float
    xgb_score: Optional[float] = None
    llm_score: Optional[float] = None
    risk_level: str
    analyst_decision: str

class DecisionUpdate(BaseModel):
    claim_id: str
    decision: str # APPROVED, REJECTED

class ClaimResponse(BaseModel):
    id: int
    claim_id: str
    claim_name: Optional[str] = None
    analyst_name: Optional[str] = None
    total_claim_amount: Optional[float] = None
    policy_annual_premium: Optional[float] = None
    incident_hour: Optional[int] = None
    vehicle_claim: Optional[float] = None
    injury_claim: Optional[float] = None
    policy_state: Optional[str] = None
    incident_severity: Optional[str] = None
    police_report_available: Optional[str] = None
    policy_bind_date: Optional[str] = None
    incident_date: Optional[str] = None
    incident_description: Optional[str] = None
    fraud_probability: Optional[float] = None
    xgb_score: Optional[float] = None
    llm_score: Optional[float] = None
    risk_level: Optional[str] = None
    analyst_decision: Optional[str] = None
    manager_decision: Optional[str] = None
    timestamp: datetime.datetime
    manager_timestamp: Optional[datetime.datetime] = None

    class Config:
        from_attributes = True


# --- LLM Fraud Analysis ---

def analyze_with_llm(claim: ClaimInput) -> float:
    """Call Claude API to get an LLM-based fraud probability score (0-1).
    Falls back to 0.5 if the API key is missing, invalid, or any error occurs.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or api_key == "your_key_here":
        return 0.5

    try:
        client = anthropic.Anthropic(api_key=api_key)

        prompt = f"""You are an expert insurance fraud analyst. Analyze the following insurance claim and estimate the probability that it is fraudulent. Return ONLY a single decimal number between 0 and 1 (e.g. 0.72), with no extra text.

Claim Details:
- Claim ID: {claim.claim_id}
- Policy Holder: {claim.claim_name}
- Total Claim Amount: ${claim.total_claim_amount:,.2f}
- Annual Premium: ${claim.policy_annual_premium:,.2f}
- Vehicle Claim: ${claim.vehicle_claim:,.2f}
- Injury Claim: ${claim.injury_claim:,.2f}
- Incident Hour: {claim.incident_hour_of_the_day}:00
- Incident Severity: {claim.incident_severity}
- Police Report Available: {claim.police_report_available}
- Policy State: {claim.policy_state}
- Policy Bind Date: {claim.policy_bind_date}
- Incident Date: {claim.incident_date}
- Incident Description: {claim.incident_description or 'Not provided'}

Based on patterns such as claim-to-premium ratio, incident timing, severity, police report availability, and the narrative description, provide a fraud probability score."""

        message = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=16,
            messages=[{"role": "user", "content": prompt}]
        )

        score = float(message.content[0].text.strip())
        return max(0.0, min(1.0, score))  # Clamp to [0, 1]

    except Exception:
        # Any error (invalid key, network, parse failure) → neutral fallback
        return 0.5

# --- API Endpoints ---

@app.get("/")
def read_index():
    return FileResponse("static/index.html")

@app.post("/api/login")
def login(req: LoginRequest):
    # Simple hardcoded authentication as requested
    if req.username == "analyst" and req.password == "password" and req.role == "analyst":
        return {"status": "success", "user": "Analyst"}
    if req.username == "manager" and req.password == "password" and req.role == "manager":
        return {"status": "success", "user": "Manager"}
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.post("/api/predict")
def predict_fraud(claim: ClaimInput):
    try:
        # Convert Pydantic model to dict
        data = claim.dict()

        # XGBoost prediction
        processed_df = utils.preprocess_claim(data, feature_cols)
        xgb_prob = float(model.predict_proba(processed_df)[:, 1][0])

        # LLM prediction
        llm_prob = analyze_with_llm(claim)

        # Weighted blend: 70% XGBoost + 30% LLM
        final_prob = (xgb_prob * 0.7) + (llm_prob * 0.3)
        risk = utils.get_risk_level(final_prob)

        return {
            "fraud_probability": round(final_prob, 4),
            "xgb_score": round(xgb_prob, 4),
            "llm_score": round(llm_prob, 4),
            "risk_level": risk
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/submit_claim")
def submit_claim(claim: ClaimSubmission, db: Session = Depends(database.get_db)):
    db_claim = database.Claim(
        claim_id=claim.claim_id,
        claim_name=claim.claim_name,
        analyst_name=claim.analyst_name,
        total_claim_amount=claim.total_claim_amount,
        policy_annual_premium=claim.policy_annual_premium,
        incident_hour=claim.incident_hour_of_the_day,
        vehicle_claim=claim.vehicle_claim,
        injury_claim=claim.injury_claim,
        policy_state=claim.policy_state,
        incident_severity=claim.incident_severity,
        police_report_available=claim.police_report_available,
        policy_bind_date=claim.policy_bind_date,
        incident_date=claim.incident_date,
        incident_description=claim.incident_description,
        fraud_probability=claim.fraud_probability,
        xgb_score=claim.xgb_score,
        llm_score=claim.llm_score,
        risk_level=claim.risk_level,
        analyst_decision=claim.analyst_decision,
        manager_decision="PENDING",
        timestamp=datetime.datetime.utcnow()
    )
    db.add(db_claim)
    db.commit()
    db.refresh(db_claim)
    return {"status": "success", "id": db_claim.id}

@app.get("/api/get_claims", response_model=List[ClaimResponse])
def get_claims(db: Session = Depends(database.get_db)):
    claims = db.query(database.Claim).order_by(database.Claim.timestamp.desc()).all()
    return claims

@app.post("/api/manager_decision")
def manager_decision(update: DecisionUpdate, db: Session = Depends(database.get_db)):
    db_claim = db.query(database.Claim).filter(database.Claim.claim_id == update.claim_id).first()
    if not db_claim:
        raise HTTPException(status_code=404, detail="Claim not found")
    
    db_claim.manager_decision = update.decision
    db_claim.manager_timestamp = datetime.datetime.utcnow()
    db.commit()
    return {"status": "success"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
