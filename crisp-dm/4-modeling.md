# 4. Modeling

Code: [`src/model.py`](../src/model.py), [`src/train.py`](../src/train.py)

## Model

A small convolutional neural network (CNN) with 29,290 parameters:

| Layer | Output |
| --- | --- |
| Input image | 1 x 28 x 28 |
| 3x3 convolution, batch norm, ReLU, max pool | 16 x 14 x 14 |
| 3x3 convolution, batch norm, ReLU, max pool | 32 x 7 x 7 |
| 3x3 convolution, batch norm, ReLU, max pool | 64 x 3 x 3 |
| Dropout 0.3, linear | 10 class scores |

We chose images and a CNN because a doodle is a simple shape, and the order of the strokes is not necessary to recognize it.

## Training

- Loss: cross-entropy.
- Optimizer: AdamW with a one-cycle learning rate, maximum 0.003.
- 12 epochs, batch size 256, random seed 0.
- We keep the epoch with the best validation accuracy: **94.8%**.

This was the first configuration that we tried. We did not tune it.
