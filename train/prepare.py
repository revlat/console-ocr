#!/usr/bin/python3
"""The picture preparation the console model was trained on (the same as slimkvm's web/ocr.js):
2x upscaling, grayscale, inverted if the picture is mostly dark, levels (darkest 0.5 % black, the most common
value white), threshold -> black text on white. Feed the model pictures prepared like this.

    prepare.py <screenshot.png> <out.png>
"""

import sys

import numpy as np
from PIL import Image


def prepare(rgb):
    """RGB array (h, w, 3) -> uint8 array (2h, 2w), 0 = ink, 255 = paper."""
    h, w = rgb.shape[:2]
    up = np.array(Image.fromarray(rgb).resize((w * 2, h * 2), Image.BICUBIC)).astype(np.int32)
    g = (up[:, :, 0] * 77 + up[:, :, 1] * 150 + up[:, :, 2] * 29) >> 8
    if g.mean() < 128:
        g = 255 - g
    hist = np.bincount(g.ravel(), minlength=256)
    n, lo, acc = g.size, 0, 0
    while lo < 255 and acc + hist[lo] < n * 0.005:
        acc += hist[lo]
        lo += 1
    bg = int(np.argmax(hist[1:]) + 1) if hist[1:].max() > hist[0] else 0   # ties: the lower value
    hi = max(lo + 1, bg - 8)
    return np.where((g - lo) * 255 / (hi - lo) < 160, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    Image.fromarray(prepare(np.array(Image.open(sys.argv[1]).convert("RGB")))).save(sys.argv[2])
