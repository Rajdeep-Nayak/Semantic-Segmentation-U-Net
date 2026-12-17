# U-Net semantic segmentation of driving scenes

[![CI](https://github.com/Rajdeep-Nayak/Semantic-Segmentation-U-Net/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajdeep-Nayak/Semantic-Segmentation-U-Net/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)

A U-Net, written from the [original paper](https://arxiv.org/abs/1505.04597), that labels every pixel of a
dashboard-camera frame as one of 13 classes: road, road line, sidewalk, car, pedestrian, pole, traffic sign,
building, vegetation and more. Frames come from the CARLA driving simulator
([Lyft-Udacity challenge dataset](https://www.kaggle.com/datasets/kumaresanmanickavelu/lyft-udacity-challenge),
5,000 frames in 5 folders).

![Input, true mask and predicted mask on test frames](docs/baseline_predictions.png)

## Results

**v1 (2024 notebook, `dataA` only, 1,000 frames):**

| Split | Pixel accuracy | Mean IoU (13 classes) | Mean IoU without the class scored 0 |
|---|---|---|---|
| Train (800 frames) | 97.5 % | 0.74 | 0.80 |
| Validation (160) | 97.0 % | 0.69 | 0.75 |
| Test (40) | 97.2 % | 0.69 | 0.75 |

The big classes are near perfect (0.89 to 0.99 IoU on test). Thin and small
classes are the weak spot: the worst three scored 0.31 to 0.47 IoU, and one class scored 0.

![Training curves](docs/baseline_training_curves.png)

**Why 97 % accuracy is the wrong headline.** Road, sky and the car's own hood cover most of every frame. A model
that never finds a single pedestrian can still score 97 % pixel accuracy. Mean IoU averages over classes, so a
missed pedestrian costs as much as a missed road. That is the number this project optimises and reports.

## v2: what I fixed after reviewing my 2024 notebook

The v1 numbers above are honest outputs of that notebook, but the notebook had problems that make them
optimistic. v2 (this code) fixes each one.

| Problem in v1 | Why it matters | Fix in v2 |
|---|---|---|
| Frames split at random | Frames are from continuous recordings, so test frames had near-copies in training. Test scores were inflated. | Whole folders (or recordings) go to one split only: `split_by_group` in [`data.py`](src/carla_seg/data.py) |
| Sigmoid output + sparse categorical cross-entropy | Sigmoid scores each class on its own; one-class-per-pixel needs softmax | Model outputs logits, loss applies softmax: [`model.py`](src/carla_seg/model.py) |
| 23 output channels for 13 classes | `argmax` could predict class ids that don't exist | 13 channels |
| Model selected on validation accuracy | Accuracy is dominated by road and sky | Best checkpoint by validation mean IoU |
| Cross-entropy only | Small classes barely move the loss | Cross-entropy + soft Dice loss: [`losses.py`](src/carla_seg/losses.py) |
| Absent classes averaged in as 0 | Drags the mean down, and hides whether a class was missing or missed | Confusion-matrix metrics; absent classes left out: [`metrics.py`](src/carla_seg/metrics.py) |
| No augmentation, 1 of 5 folders | Less variety in weather and scenes | Flips, brightness and contrast; all 5 folders |
| Notebook only | Can't be tested or re-run cleanly | Python package, CLI, unit tests, CI |

**v2 results:** run the commands below on a free Kaggle GPU (my estimate: under an hour) and paste the table that
`evaluate` prints here. Expect pixel accuracy to stay around 97 % and the test mean IoU to be lower than v1's
0.75 at first, because the test frames now come from recordings the model has never seen.

## Run it

```bash
pip install -r requirements.txt
pip install -e .

# data: download the Kaggle dataset; --data is the folder that holds dataA..dataE
python -m carla_seg.train    --data /kaggle/input/lyft-udacity-challenge --out runs/unet
python -m carla_seg.evaluate --run runs/unet        # metrics.json, per-class table, predictions.png
python -m carla_seg.predict  --model runs/unet/best.keras --image frame.png --out overlay.png
```

On Kaggle: new notebook, add the dataset, turn on the GPU, then
`!git clone https://github.com/Rajdeep-Nayak/Semantic-Segmentation-U-Net && cd Semantic-Segmentation-U-Net && pip install -e .`
and run the three commands with `!`.

Tests run on CPU in a few seconds: `pip install -r requirements-dev.txt && pytest`.

## How the model works

- **Encoder (left side of the U):** 4 steps of two 3×3 convolutions + batch norm + ReLU, then 2×2 max pooling.
  Each step halves the resolution and doubles the filters (32 → 256), learning *what* is in the picture.
- **Bottleneck:** 512 filters at 1/16 resolution, with dropout.
- **Decoder (right side):** 4 steps of 2×2 transposed convolution (upsampling) joined with the encoder output at the
  same scale (**skip connection**), then two 3×3 convolutions. Skip connections bring back the *where*: sharp
  edges of poles, lines and signs that pooling blurred away.
- **Output:** a 1×1 convolution to 13 logits per pixel; `argmax` gives the class.

## Project layout

```
src/carla_seg/
  data.py       find image/mask pairs, leak-free split, tf.data pipeline with augmentation
  model.py      U-Net
  losses.py     cross-entropy + soft Dice
  metrics.py    confusion matrix, IoU, Dice, precision, recall
  labels.py     the 13 CARLA class names
  train.py      training CLI (best checkpoint by validation mean IoU)
  evaluate.py   test-set report and prediction picture
  predict.py    overlay for one image
tests/          metrics by hand, split has no leakage, model shapes, loss goes down
notebooks/unet_baseline_2024.ipynb   the original v1 notebook with its outputs
```

## References

- O. Ronneberger, P. Fischer, T. Brox. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015.
- [Lyft-Udacity challenge dataset](https://www.kaggle.com/datasets/kumaresanmanickavelu/lyft-udacity-challenge) (CARLA simulator).
