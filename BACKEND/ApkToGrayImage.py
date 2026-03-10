import math
import numpy as np
from PIL import Image

def apk_bytes_to_gray_image(apk_bytes: bytes) -> Image.Image:
    arr = np.frombuffer(apk_bytes, dtype=np.uint8)

    if arr.size == 0:
        arr = np.zeros((1,), dtype=np.uint8)

    side = int(math.ceil(math.sqrt(arr.size)))
    padded = np.pad(arr, (0, side * side - arr.size), mode="constant", constant_values=0)
    img2d = padded.reshape((side, side))
    return Image.fromarray(img2d.astype(np.uint8), mode="L")
