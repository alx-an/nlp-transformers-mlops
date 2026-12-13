"""Сервис тональности англоязычных киноотзывов."""
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

import torch
from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).parent / "model"
LABELS = ("negative", "positive")


class Schema(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid",
                              str_strip_whitespace=True)


class Review(Schema):
    text: str = Field(min_length=1, max_length=2000,
                      examples=["The jokes fall flat and the story drags."])


class Prediction(Schema):
    label: Literal["negative", "positive"]
    confidence: float = Field(ge=0, le=1)
    p_positive: float = Field(ge=0, le=1)
    inference_ms: float = Field(ge=0)


class Health(Schema):
    status: Literal["ok"]
    model_loaded: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(2)
    app.state.tokenizer = AutoTokenizer.from_pretrained(
        ROOT, local_files_only=True)
    app.state.model = AutoModelForSequenceClassification.from_pretrained(
        ROOT, local_files_only=True).to("cpu").eval()
    yield
    del app.state.model, app.state.tokenizer


app = FastAPI(title="Movie Review Sentiment", version="1.0",
              description="BERT · English movie reviews · CPU",
              lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=ROOT.parent / "static"), name="assets")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json", title="Sentiment API — Swagger UI",
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
        swagger_favicon_url="/static/favicon-32x32.png",
        swagger_ui_parameters={"defaultModelsExpandDepth": -1,
                               "validatorUrl": None})


@app.get("/health", response_model=Health, summary="Check model status")
def health(request: Request):
    return Health(status="ok", model_loaded=request.app.state.model is not None)


@app.post("/predict", response_model=Prediction, summary="Classify a review")
def predict(review: Review, request: Request):
    state = request.app.state
    start = perf_counter()
    inputs = state.tokenizer(review.text, return_tensors="pt",
                             truncation=True, max_length=80)
    with torch.no_grad():
        probs = state.model(**inputs).logits[0].softmax(dim=0)
    index = int(probs.argmax())
    return Prediction(label=LABELS[index], confidence=round(float(probs[index]), 6),
                      p_positive=round(float(probs[1]), 6),
                      inference_ms=round((perf_counter() - start) * 1000, 3))

