# app_classifier.py
import os, json
from typing import List, Union
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
from fastapi.middleware.cors import CORSMiddleware


MODEL_DIR = os.environ.get("MODEL_DIR", "distilbert-finetuned")

app = FastAPI(title="DistilBERT Text Classification API")

# Allow local frontend origin (or "*" for quick local testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],   # allow only the port you serve the HTML from
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Try to load id2label mapping
id2label = None
try:
    with open(os.path.join(MODEL_DIR, "id2label.json"), "r", encoding="utf-8") as f:
        id2label = json.load(f)
except Exception:
    id2label = None

# Load classification pipeline
try:
    clf = pipeline("text-classification", model=MODEL_DIR, tokenizer=MODEL_DIR, return_all_scores=False)
    model_loaded = True
    load_error = None
except Exception as e:
    clf = None
    model_loaded = False
    load_error = str(e)

class PredictRequest(BaseModel):
    text: Union[str, List[str]]

#--- API Endpoints ---#
@app.get("/")
def home():
    return {
        "message": "DistilBERT Text Classification API",
        "docs": "http://127.0.0.1:8000/docs",
        "health": "http://127.0.0.1:8000/health"
    }
#--- Health Check Endpoint ---#

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_loaded, "model_dir": MODEL_DIR, "error": load_error}

#--- Prediction Endpoint ---#

@app.post("/predict")
def predict(req: PredictRequest):
    if not model_loaded or clf is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded: {load_error}")

    texts = req.text if isinstance(req.text, list) else [req.text]
    try:
        results = clf(texts)
        out = []
        for r in results:
            # r is e.g. {"label":"LABEL_0","score":0.95} or a list when return_all_scores=True
            if isinstance(r, list):
                mapped = []
                for item in r:
                    label = item["label"]
                    # map LABEL_0 to id -> label name if mapping exists
                    if id2label and label.startswith("LABEL_"):
                        idx = int(label.split("_")[1])
                        label_name = id2label.get(str(idx), label)
                    else:
                        label_name = label
                    mapped.append({"label": label_name, "score": item["score"]})
                out.append(mapped)
            else:
                label = r["label"]
                if id2label and label.startswith("LABEL_"):
                    idx = int(label.split("_")[1])
                    label_name = id2label.get(str(idx), label)
                else:
                    label_name = label
                out.append([{"label": label_name, "score": r["score"]}])
        return {"predictions": out}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
# make api for http://127.0.0.1:8000/predict for index.html 

@app.post("/predict_text")
def predict_text(req: PredictRequest):
    if not model_loaded or clf is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded: {load_error}")

    texts = req.text if isinstance(req.text, list) else [req.text]

    try:
        results = clf(texts)
        final_output = []

        # results will be a list (one result per input)
        for r in results:
            # pipeline returns: {"label": "LABEL_0", "score": 0.95}
            label = r["label"]

            # Map LABEL_0 → "positive", etc.
            if id2label and label.startswith("LABEL_"):
                idx = int(label.split("_")[1])
                label_name = id2label.get(str(idx), label)
            else:
                label_name = label

            # UI expects list of predictions per input
            final_output.append([
                {"label": label_name, "score": r["score"]}
            ])

        return {"predictions": final_output}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#--- End of File ---#