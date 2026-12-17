"""Class ids used by the CARLA simulator masks in the Lyft-Udacity challenge dataset.

The mask PNGs store the class id in the red channel; the other channels are 0.
"""

CLASS_NAMES = (
    "Unlabeled",      # 0  (mostly sky)
    "Building",       # 1
    "Fence",          # 2
    "Other",          # 3
    "Pedestrian",     # 4
    "Pole",           # 5
    "Road line",      # 6
    "Road",           # 7
    "Sidewalk",       # 8
    "Vegetation",     # 9
    "Car",            # 10 (includes the ego car's hood at the bottom of every frame)
    "Wall",           # 11
    "Traffic sign",   # 12
)
N_CLASSES = len(CLASS_NAMES)
