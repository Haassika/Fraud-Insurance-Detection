from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine
import datetime

SQLALCHEMY_DATABASE_URL = "sqlite:///./fraud_detection_v2.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class Claim(Base):
    __tablename__ = "claims"

    id = Column(Integer, primary_key=True, index=True)
    claim_id = Column(String, unique=True, index=True)
    claim_name = Column(String)
    analyst_name = Column(String)
    
    # Full Claim Details
    total_claim_amount = Column(Float)
    policy_annual_premium = Column(Float)
    incident_hour = Column(Integer)
    vehicle_claim = Column(Float)
    injury_claim = Column(Float)
    policy_state = Column(String)
    incident_severity = Column(String)
    police_report_available = Column(String)
    policy_bind_date = Column(String)
    incident_date = Column(String)
    incident_description = Column(Text, nullable=True)

    fraud_probability = Column(Float)
    xgb_score = Column(Float, nullable=True)
    llm_score = Column(Float, nullable=True)
    risk_level = Column(String) # LOW, MEDIUM, HIGH
    
    analyst_decision = Column(Text) # Using Text for longer notes
    manager_decision = Column(String, default="PENDING") # PENDING, APPROVED, REJECTED
    
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    manager_timestamp = Column(DateTime, nullable=True)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
