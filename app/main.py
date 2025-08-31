from fastapi import FastAPI
from pydantic import BaseModel
import joblib

model = joblib.load("model/sentiment_model.pkl")

class Review(BaseModel):
    text: str

app = FastAPI(title="Sentiment Analysis API")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(review: Review):
    pred = model.predict([review.text])[0]
    return {"sentiment": pred}
