from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib

app = FastAPI(title="Spam Detector")
model = joblib.load("model.joblib")


class Message(BaseModel):
    text: str


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/predict")
def predict(msg: Message):
    label = model.predict([msg.text])[0]
    confidence = model.predict_proba([msg.text])[0].max()
    return {"label": label, "confidence": round(float(confidence), 3)}