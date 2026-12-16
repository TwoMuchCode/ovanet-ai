"""Offline candidate gate. No modality or anatomical guarantee."""
import cv2
import numpy as np


def reason(bgr, version=2):
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    a = cv2.resize(gray,(256,256),interpolation=cv2.INTER_AREA).astype(float)
    if a.std()<5 or (a>225).mean()>.25 or (a>16).mean()<.08:
        return "sparse or overexposed"
    if version == 1 and (np.ptp(bgr,axis=-1)>30).mean()>.12:
        return "extensive color"
    if version == 2:
        # Flat palettes in UI captures and high-frequency uncorrelated sensor noise.
        active = gray[gray>12]
        if len(active) and np.bincount(active).max() > .55*len(active):
            return "dominant flat foreground"
        if np.std(np.diff(gray.astype(float),axis=1)) > 1.15*gray.std():
            return "weak original pixel agreement"
    # A smooth ramp can have a wide histogram but negligible local curvature.
    curvature = np.abs(cv2.Laplacian(a,cv2.CV_64F))
    if np.percentile(curvature,90)<5 or (curvature>=6).mean()<.05:
        return "too little local detail"
    diffs = np.r_[np.diff(a,axis=0).ravel(),np.diff(a,axis=1).ravel()]
    if diffs.std() > 1.05*a.std():
        return "weak neighboring pixel agreement"
    if np.unique(gray).size < 16:
        return "very few gray levels"
    return ""


def checked(content):
    from ovanet.uploads import decode, screen, UploadError
    image = decode(content)
    screen(image)
    problem = reason(image)
    if problem:
        raise UploadError(problem)
    return cv2.imdecode(np.frombuffer(content,np.uint8),cv2.IMREAD_GRAYSCALE)
