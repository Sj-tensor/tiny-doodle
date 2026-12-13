# 3. Data preparation

Code: [`src/data.py`](../src/data.py)

## Selection

We download the first 10,000 doodles of each class. This avoids the full files, which are tens of MB each.

We keep the doodles that Google's model did not recognize (7.3% of the data). Some are bad drawings, but real users also draw badly. To remove them would make the test score look better than it is.

## Strokes to images

QuickDraw stores a doodle as a list of strokes, and each stroke as a list of x values and a list of y values. `rasterize()` changes them into a 28x28 gray image:

1. Scale the doodle so that its longer side fills the image, with a 2-pixel margin. Keep its shape.
2. Move it to the center.
3. Draw the lines at 4x size, then shrink the image. This makes the lines smooth.

The training code and the web app use the same function. So a doodle from the browser gets the same treatment as a training doodle, and its size and position on the canvas do not matter.

## Split

| Split | Per class | Total | Use |
| --- | --- | --- | --- |
| Train | 8,000 | 80,000 | Fit the model |
| Validation | 1,000 | 10,000 | Choose the best epoch |
| Test | 1,000 | 10,000 | Final score only |

Every doodle has a unique `key_id`, and the code checks this. QuickDraw does not identify the person who drew a doodle, so one person can have doodles in more than one split.
