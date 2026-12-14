"""AutoML check of the hand-made model. It does not change models/tinydoodle.pt.

1. FLAML searches classic model families on the raw pixels.
2. Optuna searches the CNN shape and the training settings.
3. The best CNN and the shipped CNN are trained in full, with 3 seeds each.

All choices use validation data. The test set is scored once, at the end.

Run: python -m src.automl
"""
import json

import numpy as np
import optuna
import torch
from flaml import AutoML
from torch import nn

from src.data import CLASSES, DATASET, ROOT
from src.model import to_tensor
from src.train import BATCH, EPOCHS, accuracy

OUT = ROOT / "crisp-dm" / "4-automl.json"
FLAML_SECONDS = 300
FLAML_PER_CLASS = 2000
TRIALS = 30
TRIAL_EPOCHS = 3
SEEDS = (0, 1, 2)

# Same shape and settings as src/model.py and src/train.py
SHIPPED = {"blocks": 3, "width": 16, "kernel": 3, "dropout": 0.3, "lr": 3e-3, "weight_decay": 1e-2}


def build(config):
    layers, inputs, size = [], 1, 28
    for i in range(config["blocks"]):
        outputs = config["width"] * 2**i
        layers += [nn.Conv2d(inputs, outputs, config["kernel"], padding=config["kernel"] // 2),
                   nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2)]
        inputs, size = outputs, size // 2
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(config["dropout"]),
                         nn.Linear(inputs * size * size, len(CLASSES)))


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def fit(config, data, epochs, seed=0, trial=None):
    """Train one CNN. Return the model from its best epoch, and (loss, val accuracy) for each epoch."""
    torch.manual_seed(seed)
    images, labels = data["train_x"], data["train_y"]
    model = build(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    steps = epochs * -(-len(images) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config["lr"], total_steps=steps)
    history, best = [], None
    for epoch in range(epochs):
        model.train()
        total = 0
        for index in torch.randperm(len(images)).split(BATCH):
            index = index.numpy()
            loss = nn.functional.cross_entropy(model(to_tensor(images[index])), torch.from_numpy(labels[index]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)
        score = float(accuracy(model, data["val_x"], data["val_y"]))
        if not history or score > max(s for _, s in history):
            best = {key: value.clone() for key, value in model.state_dict().items()}
        history.append((total / len(images), score))
        if trial:
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
    model.load_state_dict(best)
    return model, history


def search_classic(data):
    flat = {split: data[f"{split}_x"].reshape(len(data[f"{split}_x"]), -1) for split in ("train", "val", "test")}
    rows = np.concatenate([np.flatnonzero(data["train_y"] == c)[:FLAML_PER_CLASS] for c in range(len(CLASSES))])
    rows = np.random.default_rng(0).permutation(rows)
    automl = AutoML()
    automl.fit(flat["train"][rows], data["train_y"][rows], X_val=flat["val"], y_val=data["val_y"],
               task="classification", metric="accuracy", eval_method="holdout", time_budget=FLAML_SECONDS,
               estimator_list=["lgbm", "xgboost", "rf", "extra_tree"], retrain_full=False, seed=0, verbose=1)
    return {
        "train_doodles": len(rows),
        "seconds": FLAML_SECONDS,
        "val_accuracy_by_family": {name: 1 - loss for name, loss in automl.best_loss_per_estimator.items()
                                   if np.isfinite(loss)},
        "best_family": automl.best_estimator,
        "best_config": automl.best_config,
        "test_accuracy": float((automl.predict(flat["test"]) == data["test_y"]).mean()),
    }


def search_cnn(data):
    def objective(trial):
        config = {
            "blocks": trial.suggest_int("blocks", 2, 3),
            "width": trial.suggest_categorical("width", [8, 16, 24, 32]),
            "kernel": trial.suggest_categorical("kernel", [3, 5]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "lr": trial.suggest_float("lr", 5e-4, 2e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        }
        trial.set_user_attr("parameters", parameters(build(config)))
        _, history = fit(config, data, TRIAL_EPOCHS, trial=trial)
        return max(score for _, score in history)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    study.enqueue_trial(SHIPPED)  # trial 0: the shipped model, with the same short training
    study.optimize(objective, n_trials=TRIALS)
    return {
        "epochs_per_trial": TRIAL_EPOCHS,
        "best_config": study.best_params,
        "importance": optuna.importance.get_param_importances(study),
        "trials": [{"number": t.number, "state": t.state.name, "val_accuracy": t.value,
                    "parameters": t.user_attrs["parameters"], **t.params} for t in study.trials],
    }


def compare(configs, data):
    result = {}
    for name, config in configs.items():
        runs = []
        for seed in SEEDS:
            model, history = fit(config, data, EPOCHS, seed)
            runs.append({"seed": seed, "val_accuracy": max(score for _, score in history),
                         "test_accuracy": float(accuracy(model, data["test_x"], data["test_y"])),
                         "history": history})
            print(name, runs[-1], flush=True)
        result[name] = {"config": config, "parameters": parameters(model), "runs": runs}
    return result


def main():
    data = dict(np.load(DATASET))
    result = {"flaml": search_classic(data)}
    print(json.dumps(result, indent=2), flush=True)
    result["optuna"] = search_cnn(data)
    result["full_training"] = compare({"shipped": SHIPPED, "optuna_best": result["optuna"]["best_config"]}, data)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
