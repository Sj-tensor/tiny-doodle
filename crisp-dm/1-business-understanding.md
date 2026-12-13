# 1. Business understanding

## Goal

A person draws a doodle on a web page, and the app guesses what it is after each stroke.

## Scope

- 10 classes: apple, bat, car, cat, fish, flower, house, star, tree, umbrella.
- The model is small enough to train and run on a normal CPU.
- The app runs on the user's own computer.

Out of scope: all 345 QuickDraw classes, user accounts, and saving drawings.

## How we judge the result

- **Accuracy** on test doodles that the model did not see in training. The classes have equal sizes, so a random guess scores 10%.
- The model must clearly beat a simple baseline that has no neural network (see [5. Evaluation](5-evaluation/5-evaluation.md)).
- The app must guess correctly from real mouse input, not only from dataset files.
