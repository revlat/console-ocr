#!/usr/bin/python3
"""Real captures of a console (HDMI capture card, raw YUYV -> PNG, see show.sh) into test sets like gen.py makes them:
  real-clean: the raw capture, prepared like slimkvm (prepare.py)
  real-h264:  the raw capture through H.264 (libx264, 4 Mbit/s, like gen.py's stream), then prepared
Each with whole screens (<name>.png/.txt, meta.jsonl, kind = font) and single lines cut on the known
character grid (lines/<name>-<k>.png/.txt), cut like gen.py's cut_line.

    makesets.py <dir with <font>.png, <font>.gt.txt> <out dir> <gen.py dir>
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

src, out, gendir = sys.argv[1:4]
sys.path.insert(0, gendir)
from prepare import prepare  # noqa: E402

GRID = {"Fixed16": (8, 16), "VGA16": (8, 16), "TerminusBoldVGA16": (8, 16), "Terminus32x16": (16, 32)}


def h264(rgb, bitrate="4M", hold=8):
    h, w = rgb.shape[:2]
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = os.path.join(tmp, "s.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-b:v", bitrate,
                        "-maxrate", bitrate, "-bufsize", bitrate, "-g", "50", "-pix_fmt", "yuv420p", mp4],
                       input=rgb.tobytes() * hold, check=True)
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)[-1]


for variant in ("real-clean", "real-h264"):
    d = os.path.join(out, variant)
    os.makedirs(os.path.join(d, "lines"), exist_ok=True)
    meta = open(os.path.join(d, "meta.jsonl"), "w")
    for name, (cw, ch) in GRID.items():
        rgb = np.array(Image.open(os.path.join(src, name + ".png")).convert("RGB"))
        if variant == "real-h264":
            rgb = h264(rgb)
        pic = prepare(rgb)
        lines = open(os.path.join(src, name + ".gt.txt")).read().splitlines()
        Image.fromarray(pic).save(os.path.join(d, name + ".png"))
        open(os.path.join(d, name + ".txt"), "w").write("\n".join(lines) + "\n")
        meta.write(json.dumps({"id": name, "kind": name, "font": name}) + "\n")
        for k, t in enumerate(lines):
            gt = " ".join(t.split())
            if not gt:
                continue
            x0, x1, y0, y1 = 0, len(t) * cw, k * ch, (k + 1) * ch   # picture is 2x: prepare() upscales
            X0, X1 = max(0, x0 * 2 - 6), min(pic.shape[1], x1 * 2 + 6)
            crop = np.pad(pic[y0 * 2:y1 * 2, X0:X1], 10, constant_values=255)
            Image.fromarray(crop).save(os.path.join(d, "lines", f"{name}-{k:02d}.png"))
            open(os.path.join(d, "lines", f"{name}-{k:02d}.txt"), "w").write(gt + "\n")
    print(variant, "done")
