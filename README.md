# Spam SMS Detector

AI model jo SMS ko spam ya ham classify karta hai. TF-IDF + Naive Bayes, FastAPI backend, simple web UI.

## Run locally
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python train.py
    uvicorn app:app --reload

Open http://localhost:8000