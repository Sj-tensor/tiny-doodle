# TinyDoodle

[![TinyDoodle guesses a cat while a person draws it. Click to watch the demo video.](reports/demo-preview.gif)](https://youtu.be/1E9yh3Lk9ls)

**[▶ Watch the demo video](https://youtu.be/1E9yh3Lk9ls)** (9 minutes, with sound)

**[📄 Read the project report (PDF)](report/report.pdf)**

Draw a doodle on a web page. A small neural network guesses what it is.

TinyDoodle knows 10 classes: apple, bat, car, cat, fish, flower, house, star, tree, and umbrella.
It guesses **95.0%** of 10,000 unseen [QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset) doodles correctly. The model has 29,290 parameters, and its file is about 125 KB.

![Example doodles](crisp-dm/2-data-understanding/figures/examples.png)

## Run the app

You need Python 3.13 and [uv](https://docs.astral.sh/uv/). The trained model is in the repo, so you do not need to train it.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
uvicorn app.backend.main:app
```

Open http://localhost:8000 and draw.

## Train the model again

```bash
python -m src.data      # download the doodles and make the images (about 1 minute, 60 MB)
python -m src.train     # train (about 3 minutes on a 16-core CPU)
python -m src.evaluate  # write the scores and figures to crisp-dm/5-evaluation
python -m src.automl    # optional: AutoML check of the model (about 45 minutes)
python -m pytest        # run the tests
```

## Folders

| Path | Contents |
| --- | --- |
| `src/` | Data preparation, model, training, evaluation |
| `models/` | The trained model |
| `app/backend/` | FastAPI server |
| `app/frontend/` | Drawing page |
| `tests/` | Tests |
| `crisp-dm/` | The write-up, one part for each [CRISP-DM](https://en.wikipedia.org/wiki/Cross-industry_standard_process_for_data_mining) phase |
| `report/` | The project report (LaTeX and PDF) |
| `reports/` | Slides and speaking notes |
| `notebooks/` | Early exploration |

## Data credit

The doodles come from Google's [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
