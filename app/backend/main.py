"""Web server: serves the drawing page and guesses doodles.

Run from the project root: uvicorn app.backend.main:app
"""
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, FiniteFloat

from src.data import ROOT
from src.model import load_model, predict

app = FastAPI(title="TinyDoodle")
model = load_model()

Coordinates = Annotated[list[FiniteFloat], Field(min_length=1, max_length=5000)]


class Doodle(BaseModel):
    # Same shape as QuickDraw: [[xs, ys], [xs, ys], ...]
    strokes: list[tuple[Coordinates, Coordinates]] = Field(min_length=1, max_length=500)


@app.get("/")
def page():
    # no-cache: the browser must check for a newer page each time
    return FileResponse(ROOT / "app" / "frontend" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/examples")
def examples():
    # 3 real QuickDraw doodles for each class: {"apple": [strokes, ...], ...}
    return FileResponse(ROOT / "app" / "frontend" / "examples.json")


@app.post("/api/guess")
def guess(doodle: Doodle):
    if any(len(xs) != len(ys) for xs, ys in doodle.strokes):
        raise HTTPException(422, "Each stroke must have the same number of x and y values.")
    return [{"name": name, "probability": p} for name, p in predict(model, doodle.strokes)[:3]]
