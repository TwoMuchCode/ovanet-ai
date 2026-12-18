"""Experimental dark-region outlines on the unchanged viewer grid."""
import cv2
import numpy as np


def outlines(raw, region, probability=None):
    """Keep compact, enclosed regions that are darker than their surroundings."""
    gray = cv2.GaussianBlur(raw, (7, 7), 1.3)
    interior = cv2.erode(region.astype(np.uint8), np.ones((7, 7), np.uint8))
    if probability is None:
        fields = [gray < level for level in np.arange(.06, .49, .04)]
    else:
        fields = [probability > .5]
    candidates = []
    for field in fields:
        contours, _ = cv2.findContours(field.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not 28 <= area <= 2200 or area < .76 * cv2.contourArea(cv2.convexHull(c)):
                continue
            x, y, w, h = cv2.boundingRect(c)
            if min(w,h) < .4*max(w,h) or min(x,y,len(raw)-y-h,raw.shape[1]-x-w) < 4:
                continue
            patch = np.s_[y-4:y+h+4, x-4:x+w+4]
            mask = np.zeros((h+8,w+8), np.uint8)
            cv2.drawContours(mask,[c],0,1,-1,offset=(4-x,4-y))
            inside = mask.astype(bool)
            if interior[patch][inside].mean() < .95:
                continue
            ring = cv2.dilate(mask, np.ones((7,7),np.uint8)).astype(bool) & ~inside
            dark = gray[patch][inside].mean()
            contrast = gray[patch][ring].mean() - dark
            if contrast >= .075:
                candidates.append((contrast * np.sqrt(area) / (1+dark), patch, inside))
    result = np.zeros(raw.shape, np.int32)
    count = 0
    for _, patch, inside in sorted(candidates, key=lambda item: -item[0]):
        if np.any(result[patch][inside]):
            continue
        count += 1
        result[patch][inside] = count
    return result


def boundaries(labels):
    """Polygons in the viewer grid. Keep only live, transient geometry."""
    result = []
    for k in np.unique(labels):
        if not k:
            continue
        binary = (labels == k).astype(np.uint8)
        paths, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        path = max(paths, key=cv2.contourArea)
        result.append(dict(points=path[:, 0].tolist(), pixels=int(binary.sum())))
    return result
