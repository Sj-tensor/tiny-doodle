"""Score the model on test doodles that it did not see in training.

Run: python -m src.evaluate
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import CLASSES, DATASET, ROOT
from src.model import load_model, to_tensor

OUT = ROOT / "crisp-dm" / "5-evaluation"


def baseline(data):
    """Simple method to beat: pick the class whose average training image is nearest."""
    means = np.stack([data["train_x"][data["train_y"] == c].mean(0).ravel() for c in range(len(CLASSES))])
    test = data["test_x"].reshape(len(data["test_x"]), -1).astype(float)
    distance = (means**2).sum(1) - 2 * test @ means.T
    return distance.argmin(1)


def main():
    data = dict(np.load(DATASET))
    images, labels, recognized = data["test_x"], data["test_y"], data["test_recognized"]
    with torch.no_grad():
        probabilities = load_model()(to_tensor(images)).softmax(1).numpy()
    predicted = probabilities.argmax(1)
    correct = predicted == labels
    top3 = (np.argsort(-probabilities, 1)[:, :3] == labels[:, None]).any(1)

    confusion = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(confusion, (labels, predicted), 1)

    metrics = {
        "test_doodles": len(labels),
        "baseline_accuracy": float((baseline(data) == labels).mean()),
        "accuracy": float(correct.mean()),
        "top3_accuracy": float(top3.mean()),
        "accuracy_recognized": float(correct[recognized].mean()),
        "accuracy_not_recognized": float(correct[~recognized].mean()),
        "not_recognized_doodles": int((~recognized).sum()),
        "accuracy_per_class": {name: float(correct[labels == c].mean()) for c, name in enumerate(CLASSES)},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(confusion, cmap="Blues", vmax=100)  # cap the color so that mistakes are visible
    for row in range(len(CLASSES)):
        for col in range(len(CLASSES)):
            ax.text(col, row, confusion[row, col], ha="center", va="center",
                    color="white" if confusion[row, col] > 60 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="Model guess", ylabel="True class", title="Guesses on the test set (1,000 doodles per class)")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png", dpi=120)

    # The mistakes that the model was most sure about
    wrong = np.flatnonzero(~correct)
    wrong = wrong[np.argsort(-probabilities[wrong].max(1))][:20]
    fig, axes = plt.subplots(4, 5, figsize=(10, 9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(255 - images[i], cmap="gray")
        ax.set_title(f"true: {CLASSES[labels[i]]}\nguess: {CLASSES[predicted[i]]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "worst_mistakes.png", dpi=120)


if __name__ == "__main__":
    main()
