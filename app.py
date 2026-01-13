from fastapi import FastAPI
from pydantic import BaseModel
from src.pipeline.predict_pipeline import predictPipeline

app = FastAPI(title="Customer Churn prediction API")

class ChurnInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    
@app.post("/predict")
def predict_churn(data: ChurnInput):
    pipeline = predictPipeline()
    result = pipeline.predict(data.dict())
    return {"churn_probability": result}


 
    
