## How it works

**1. The model: a U-Net.** A U-Net has two halves. The *encoder* shrinks the image step by step and learns
*what* is in it (road, car, person). The *decoder* grows it back to full size. **Skip connections** pass the
sharp details from each encoder step straight to the decoder step of the same size, so edges of the road,
poles and people stay sharp. This is the architecture from the 2015 U-Net paper.

**2. Fast enough for a website.** The web model uses **MobileNetV2** (pre-trained on ImageNet) as the encoder
and a U-Net decoder built from separable convolutions: 2.9 M parameters, about 18 frames per second on a
4-core CPU at 192 x 320. The original from-scratch U-Net (8.6 M parameters) is still in the repository.

**3. Data.** 7,000 real dashcam photos from BDD100K (US cities, day and night, rain and snow) plus 1,700
frames from 4 drives in the CARLA simulator. The 19 original classes are grouped into the 5 a driver cares
about: drivable road, off-road ground, vehicle, person, everything else.

**4. Training.** Cross-entropy plus soft Dice loss (so small classes like people count), unlabelled pixels
ignored, flips and colour changes for variety. The checkpoint with the best mean IoU on held-out real photos
is kept.

**5. The banner.** For every frame the app looks at a trapezoid in front of the car (the white outline):
- **CLEAR**: at least 70 % of it is drivable road and nothing is in it
- **CAUTION**: less road, or a vehicle is in it
- **STOP**: a person is in it, a vehicle fills it, or there is little road left

**Limits.** This is a portfolio project, not a safety system. The model has only seen US roads and a
simulator, so unusual roads (unmarked Indian lanes, mud tracks) and odd camera angles are harder for it.
Each frame is judged on its own, with no tracking over time.
