# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from .predictor import predict_next_day

app = FastAPI()

class Req(BaseModel):
    ticker: str

class Res(BaseModel):
    next_close: float

@app.post("/predict", response_model=Res)
def predict(req: Req):
    price = predict_next_day(req.ticker)
    return {"next_close": price}
