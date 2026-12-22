"""Guess a handwritten digit (0 to 9) from an image file.

Install:  pip install tensorflow numpy scipy pillow
Run:      python guess_digit.py my_photo.jpg

Keep this file in the same folder as handwriting_guesser.keras.
Use one digit, written in dark pen on plain white paper.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

MODEL_FILE = Path(__file__).parent / "handwriting_guesser.keras"


def prepare_image(path):
    """Turn a photo into a 28x28 image that looks like the training data."""
    img = Image.open(path).convert("L")
    img.thumbnail((400, 400))
    a = np.asarray(img, dtype="float32")

    # Make the digit light on a dark background
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(border) > 127:
        a = 255 - a
        border = 255 - border

    # Remove the paper color, texture and shadows
    a = np.clip(a - np.median(border), 0, None)
    if a.max() < 30:
        raise ValueError("No digit found. Use dark ink on plain, light paper.")
    a = a / a.max()
    a[a < 0.35] = 0

    # Crop to the digit and shrink it to fit a 20x20 box
    ys, xs = np.where(a > 0)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = 20 / max(a.shape)
    width = max(1, round(a.shape[1] * scale))
    height = max(1, round(a.shape[0] * scale))
    small = Image.fromarray((a * 255).astype("uint8")).resize(
        (width, height), Image.Resampling.LANCZOS)

    # Place it in the center of a 28x28 image
    canvas = np.zeros((28, 28), dtype="float32")
    top, left = (28 - height) // 2, (28 - width) // 2
    canvas[top:top + height, left:left + width] = np.asarray(small) / 255
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (13.5 - cy, 13.5 - cx), order=1)
    return np.clip(canvas / canvas.max(), 0, 1)


def guess_digit(path, model):
    """Return the top three guesses as (digit, confidence) pairs."""
    image = prepare_image(path)
    scores = model.predict(image[None, ..., None], verbose=0)[0]
    return [(int(d), float(scores[d])) for d in scores.argsort()[::-1][:3]]


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python guess_digit.py my_photo.jpg")
    if not MODEL_FILE.exists():
        sys.exit(f"Cannot find {MODEL_FILE.name}. Put it next to this file.")

    from tensorflow import keras
    model = keras.models.load_model(MODEL_FILE)

    for path in sys.argv[1:]:
        try:
            top3 = guess_digit(path, model)
        except (OSError, ValueError) as error:
            print(f"{path}: {error}")
            continue
        print(f"{path}: my guess is {top3[0][0]} ({top3[0][1]:.1%} confident)")
        print("  Top 3:", ", ".join(f"{d} ({p:.1%})" for d, p in top3))


if __name__ == "__main__":
    main()
