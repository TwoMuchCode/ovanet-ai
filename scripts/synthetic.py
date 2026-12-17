"""Nonmedical texture for workflow and layout tests only."""
import cv2
import numpy as np


def structured_texture(pixels):
    """Add radial shading and local structure to a seeded fixture."""
    h, w = pixels.shape
    y, x = np.ogrid[-1:1:h*1j, -1:1:w*1j]
    shaded = (pixels * np.exp(-x*x - y*y)).astype(np.uint8)
    return cv2.GaussianBlur(shaded, (7, 7), 1.5)
