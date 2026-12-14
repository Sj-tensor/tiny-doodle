import numpy as np
from fastapi.testclient import TestClient

from app.backend.main import app
from src.data import CLASSES, rasterize

client = TestClient(app)

HOUSE = [
    [[50, 50, 200, 200, 50], [120, 250, 250, 120, 120]],
    [[40, 125, 210], [120, 30, 120]],
    [[110, 110, 140, 140], [250, 190, 190, 250]],
]


def test_position_and_size_do_not_change_the_image():
    moved = [[[x * 3 + 70 for x in xs], [y * 3 + 10 for y in ys]] for xs, ys in HOUSE]
    assert np.abs(rasterize(HOUSE).astype(int) - rasterize(moved)).max() <= 1


def test_one_dot_is_drawn():
    assert rasterize([[[5], [5]]]).max() > 0


def test_guess_house():
    result = client.post("/api/guess", json={"strokes": HOUSE}).json()
    assert len(result) == 3
    assert result[0]["name"] == "house"


def test_bad_input_is_rejected():
    for strokes in ([], [[[], []]], [[[1, 2], [1]]]):
        assert client.post("/api/guess", json={"strokes": strokes}).status_code == 422


def test_page_loads():
    assert "TinyDoodle" in client.get("/").text


def test_examples_are_guessed_correctly():
    examples = client.get("/api/examples").json()
    assert list(examples) == CLASSES
    for name, drawings in examples.items():
        for strokes in drawings:
            assert client.post("/api/guess", json={"strokes": strokes}).json()[0]["name"] == name
