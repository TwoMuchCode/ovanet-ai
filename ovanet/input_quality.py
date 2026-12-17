"""Non-diagnostic checks on the original decoded image, before resizing."""
import cv2
import numpy as np


def rejection_reason(image):
    """Reject sparse grayscale palettes and incoherent noise, independent of labels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Ignore the black background common around legitimate scan sectors.
    counts = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()[13:]
    if np.partition(counts, -12)[-12:].sum() > .98 * counts.sum():
        return "Too few distinct foreground tones. Choose an original grayscale scan."
    # Exclude constant margins only for this check, never for scoring.
    x, y, w, h = cv2.boundingRect(cv2.absdiff(gray, int(gray[0, 0])))
    area = gray[y:y+h, x:x+w] if min(w, h) >= 64 else gray
    if noise_like(area):
        return "The image resembles random noise. Choose a clearer original ultrasound frame."
    return ""


def noise_like(gray):
    """Detect strong, spatially incoherent texture along both axes.

    For independent samples the mean squared neighbour difference approaches
    twice the variance. Require >1.25² in both directions across most tiles.
    Native resolution avoids creating correlations through interpolation.
    """
    h, w = gray.shape
    votes = 0
    means, spreads = [], []
    for i in range(3):
        for j in range(3):
            tile = gray[i*h//3:(i+1)*h//3, j*w//3:(j+1)*w//3]
            mean, std = cv2.meanStdDev(tile)
            sigma = std.item()
            means.append(mean.item())
            spreads.append(sigma)
            if sigma <= 0:
                continue
            horizontal = tile[:, 1:]
            vertical = tile[1:, :]
            limit = (1.25 * sigma) ** 2
            if (cv2.norm(horizontal, tile[:, :-1], cv2.NORM_L2SQR) > horizontal.size * limit
                    and cv2.norm(vertical, tile[:-1, :], cv2.NORM_L2SQR) > vertical.size * limit):
                votes += 1
    # Smoothing makes adjacent noise samples agree. Check for a stationary
    # field with almost identical brightness and contrast in all nine regions.
    scale = np.mean(spreads)
    stationary = scale > 0 and np.std(means) < .12 * scale and np.std(spreads) < .08 * scale
    return votes >= 6 or stationary
