# 6. Deployment

The app runs on your own computer. It is not on a public server.

## Parts

- **Page** ([`app/frontend/index.html`](../app/frontend/index.html)): records the strokes and sends them to the server while you draw. The glow color shows the guess, and its strength shows how sure the model is. The buttons at the bottom draw real QuickDraw doodles from `examples.json`.
- **Server** ([`app/backend/main.py`](../app/backend/main.py)): a FastAPI app that loads the model once, makes the image, and returns the 3 best guesses. It does not save drawings.

Start it from the project root:

```bash
uvicorn app.backend.main:app
```

## API

`POST /api/guess`

```json
{"strokes": [[[50, 200, 125, 50], [120, 120, 30, 120]]]}
```

Each stroke is `[x values, y values]`. Any scale works. The answer is a list of `{"name", "probability"}`, best guess first. Bad input gets status 422.

## Before you make it public

- Put it behind a server with HTTPS and a request limit.
- Decide what to show when the doodle is not one of the 10 classes.
