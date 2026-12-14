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

This was the first configuration that we tried. We did not tune it before we built the app.

## AutoML check

Code: [`src/automl.py`](../src/automl.py). All numbers: [`4-automl.json`](4-automl.json).

After the app worked, we used AutoML to test our choice. The searches used validation data only.

1. **FLAML** searched 4 types of tree models on the raw pixels for 300 seconds, with 20,000 training doodles. The best one, LightGBM, scored 85.8% on the test set.
2. **Optuna** searched the CNN shape and the training settings: 30 trials, at most 3 epochs each. The peak learning rate had the largest effect.

We then trained our CNN and the best Optuna CNN for 12 epochs, with 3 random seeds each:

| | Our CNN | Best Optuna CNN |
| --- | --- | --- |
| Parameters | 29,290 | 153,754 |
| Mean test accuracy | 95.08% | 95.74% |

The larger CNN is a little better, but it has 5.2 times the parameters. We kept the small one.
