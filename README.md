# U-Net semantic segmentation of driving scenes

[![CI](https://github.com/Rajdeep-Nayak/Semantic-Segmentation-U-Net/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajdeep-Nayak/Semantic-Segmentation-U-Net/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/rajdeep02n/Self_Driving_Cars)

A U-Net, written from the [original paper](https://arxiv.org/abs/1505.04597), that labels every pixel of a
dashboard-camera frame as one of 13 classes: road, road line, sidewalk, car, pedestrian, pole, traffic sign,
building, vegetation and more. Frames come from the CARLA driving simulator
([Lyft-Udacity challenge dataset](https://www.kaggle.com/datasets/kumaresanmanickavelu/lyft-udacity-challenge),
5,000 frames in 5 folders).

**Live website: [try it here](https://huggingface.co/spaces/rajdeep02n/Self_Driving_Cars)** (upload a road photo or video; no sign-up needed).

![Input, true mask and predicted mask on test frames](docs/baseline_predictions.png)

## Website: where can the car drive?

**Live:** https://huggingface.co/spaces/rajdeep02n/Self_Driving_Cars

![Demo: camera on the left, model output on the right](docs/web_demo.gif)

A web app built on this project. Upload a **photo or a video** from a car's front camera and it returns it
coloured by what the car can do:

| Colour | Meaning |
|---|---|
| Green | Drivable road: the car can go here |
| Orange | Off-road ground (sidewalk, grass): do not drive |
| Red | Vehicle |
| Magenta | Person |

A banner on every frame says **CLEAR**, **CAUTION** or **STOP**, based on what is inside the white outline in
front of the car. The site also has a demo drive, a results page and a "how it works" page.

| Try a photo | Try a video |
|---|---|
| ![Photo tab](docs/web_photo.png) | ![Video tab](docs/web_video.png) |

**The model behind the site** is a faster U-Net: a MobileNetV2 encoder pre-trained on ImageNet with a U-Net
decoder (2.9 M parameters, about 18 frames per second on a 4-core CPU, in batches). It was trained on 7,000 real dashcam
photos ([BDD100K](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation)) plus 1,700
frames from 4 drives in the CARLA simulator
([dataset](https://huggingface.co/datasets/nightmare-nectarine/segmentation-carla-driving)), so it works on
real roads too, not only in the simulator.

**Results of the web model** on images it never trained on: 600 real BDD100K validation photos (another 400 were
used only to pick the best epoch) and 167 frames from a CARLA drive left out of training.

| | Real photos | Simulator |
|---|---|---|
| Pixel accuracy | 96.1% | 98.3% |
| **Mean IoU** | **0.74** | **0.77** |

| Class | IoU, real | IoU, simulator |
|---|---|---|
| Background | 0.96 | 0.98 |
| Drivable road | 0.93 | 0.98 |
| Off-road | 0.54 | 0.93 |
| Vehicle | 0.87 | 0.88 |
| Person | 0.38 | 0.07 |

People are the hardest class: they cover 0.3 % of pixels and are often small and far away. The simulator drive
has almost no people, so its Person score means little.

If the page takes about a minute to open, the free server is waking up from sleep.

Run it yourself: `pip install -r space/requirements.txt && python app.py`, then open http://127.0.0.1:7860.
To put it online for free, see [Deploy the website](#deploy-the-website).

## Original U-Net (from-scratch, Lyft-Udacity data)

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
  drive_model.py   fast U-Net (MobileNetV2 encoder) for the website, 5 driving classes
  train_drive.py   trains it on real dashcam photos + simulator frames
  drive_infer.py   photo and video inference, colours, CLEAR / CAUTION / STOP banner
app.py          the website (Gradio)
models/         trained web model and its test metrics
assets/         demo video, example photos and clip, result pictures
scripts/        data preparation and demo asset generation
space/          Hugging Face Space config
tests/          metrics by hand, split has no leakage, model shapes, loss goes down, banner logic
notebooks/unet_baseline_2024.ipynb   the original v1 notebook with its outputs
```

## Deploy the website

The live copy runs at [rajdeep02n/Self_Driving_Cars](https://huggingface.co/spaces/rajdeep02n/Self_Driving_Cars) on Hugging Face Spaces. You can run your own for free:

1. Sign up at huggingface.co, click **New Space**, pick **Gradio** and the free CPU, and create it empty.
2. Under your Hugging Face **Settings, Access Tokens**, create a token with **Write** access.
3. In this GitHub repo: **Settings, Secrets and variables, Actions**. Add the secret `HF_TOKEN` (the token)
   and the variable `HF_SPACE` (for example `your-username/where-can-the-car-drive`).
4. **Actions, Deploy website to Hugging Face Spaces, Run workflow.** After that, every push to `main` that
   changes the app redeploys it.

Retrain the web model: `python scripts/prepare_drive_data.py --bdd ... --carla ...`, then
`python -m carla_seg.train_drive`, then `python scripts/make_demo_assets.py` to rebuild the demo video and
result pictures.

## References

- O. Ronneberger, P. Fischer, T. Brox. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015.
- [Lyft-Udacity challenge dataset](https://www.kaggle.com/datasets/kumaresanmanickavelu/lyft-udacity-challenge) (CARLA simulator).
- M. Sandler et al. [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381), 2018.
- F. Yu et al. [BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning](https://doi.org/10.1109/CVPR42600.2020.00271), CVPR 2020. Images used under the BDD100K data license (non-commercial, educational use).
- [CARLA driving episodes with segmentation](https://huggingface.co/datasets/nightmare-nectarine/segmentation-carla-driving) (MIT license).
