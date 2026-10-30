from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predictor import load_predictor

STATIC = Path(__file__).parent / "static"
predictor = load_predictor(os.getenv("MODEL_KIND", "auto"))

app = FastAPI(title="Fake News Detector", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000)
    explain: bool = True


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": predictor.kind}


@app.get("/api/info")
def info():
    return predictor.info()


@app.post("/api/predict")
def predict(body: PredictIn):
    text = body.text.strip()
    if len(text.split()) < 3:
        raise HTTPException(status_code=422, detail="Please paste at least a few sentences of the article.")
    return predictor.predict(text, explain=body.explain)
