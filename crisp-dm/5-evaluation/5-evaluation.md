# 5. Evaluation

Code: [`src/evaluate.py`](../../src/evaluate.py). All numbers: [`metrics.json`](metrics.json).

## Results on 10,000 test doodles

| Measure | Score |
| --- | --- |
| Random guess | 10.0% |
| Baseline: nearest average image | 69.6% |
| **TinyDoodle** | **95.0%** |
| Correct answer is in the top 3 | 98.3% |

The baseline compares a doodle with the average training image of each class and picks the nearest one.

Drawing quality has a large effect:

| Test doodles | Count | Accuracy |
| --- | --- | --- |
| Recognized by Google's model | 9,265 | 97.6% |
| Not recognized by Google's model | 735 | 61.9% |

## Mistakes

![Confusion matrix](figures/confusion_matrix.png)

House is the easiest class (98.3%). Bat is the hardest (90.8%). The most common mistakes are cats and fish that the model calls bats, and mix-ups between flowers and trees.

![Mistakes that the model was most sure about](figures/worst_mistakes.png)

Some of these "mistakes" are wrong labels. For example, the first one is a clear drawing of a car with the label "umbrella". So 100% is not possible on this data.

## Limits

- The model always picks one of its 10 classes. If you draw a dog, it still gives one of the 10 names, and it can show a high percentage.
- It guesses after each stroke, but it was trained on finished doodles. Early guesses can be wrong. We did not measure this.
- We checked the browser app by hand with a house and a star only. Both were correct.
