"""Train the model. Keeps the epoch with the best validation accuracy.

Run: python -m src.train
"""
import numpy as np
import torch
from torch import nn

from src.data import DATASET
from src.model import MODEL_PATH, build_model, to_tensor

EPOCHS = 12
BATCH = 256


@torch.no_grad()
def accuracy(model, images, labels):
    model.eval()
    correct = sum(
        (model(to_tensor(images[i:i + 1000])).argmax(1).numpy() == labels[i:i + 1000]).sum()
        for i in range(0, len(images), 1000)
    )
    return correct / len(images)


def main():
    torch.manual_seed(0)
    data = np.load(DATASET)
    train_x, train_y, val_x, val_y = (data[key] for key in ("train_x", "train_y", "val_x", "val_y"))

    model = build_model()
    print(f"parameters: {sum(p.numel() for p in model.parameters())}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    steps = EPOCHS * -(-len(train_x) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()

    best = 0
    MODEL_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0
        for index in torch.randperm(len(train_x)).split(BATCH):
            index = index.numpy()
            loss = loss_fn(model(to_tensor(train_x[index])), torch.from_numpy(train_y[index]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)
        score = accuracy(model, val_x, val_y)
        print(f"epoch {epoch}: train loss {total / len(train_x):.4f}, val accuracy {score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), MODEL_PATH)
    print(f"best val accuracy {best:.4f}, saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
