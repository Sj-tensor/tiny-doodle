import torch
from torch import nn

from src.data import CLASSES, ROOT, rasterize

MODEL_PATH = ROOT / "models" / "tinydoodle.pt"


def build_model():
    def block(inputs, outputs):
        return [nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2)]

    return nn.Sequential(
        *block(1, 16), *block(16, 32), *block(32, 64),  # 28 -> 14 -> 7 -> 3
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 3 * 3, len(CLASSES)),
    )


def to_tensor(images):
    """(N, 28, 28) uint8 array -> (N, 1, 28, 28) float tensor from 0 to 1."""
    return torch.from_numpy(images).float().div(255).unsqueeze(1)


def load_model():
    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(model, strokes):
    """Return [(class name, probability), ...], best guess first."""
    probabilities = model(to_tensor(rasterize(strokes)[None])).softmax(1)[0].tolist()
    return sorted(zip(CLASSES, probabilities), key=lambda pair: -pair[1])
