import cv2
import numpy as np

def rgb_to_gray(img):
    gray = cv2.cvtColor((img * 127.5 + 127.5).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = gray / 127.5 - 1
    return np.expand_dims(gray, axis=-1)
