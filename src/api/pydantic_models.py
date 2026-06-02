from pydantic import BaseModel

class CustomerInput(BaseModel):
    Total_Transaction_Amount: float
    Average_Transaction_Amount: float
    Transaction_Count: float
    Std_Transaction_Amount: float
    Recency: float
    Frequency: float
    Monetary: float


class PredictionOutput(BaseModel):
    risk_probability: float
    risk_class: int

    