from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import pickle

app = FastAPI()

model = pickle.load(open("model.pkl", "rb"))
vec = pickle.load(open("vectorizer.pkl", "rb"))

@app.get("/", response_class=HTMLResponse)
def home():
    return open("index.html").read()

@app.post("/predict")
def predict(text: str):
    X = vec.transform([text])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X).max()

    result = "Real News" if pred == 1 else "Fake News"

    return {
        "prediction": result,
        "confidence": round(prob * 100, 2)
    }
