# main.py
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .predictor import predict_next_day

app = FastAPI()

class Req(BaseModel):
    ticker: str = Field(pattern=r"^[A-Z][A-Z0-9.-]{0,11}$")

class Res(BaseModel):
    next_close: float

@app.post("/predict", response_model=Res)
def predict(req: Req):
    price = predict_next_day(req.ticker)
    return {"next_close": price}
