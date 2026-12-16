"""Local, non-identifying artifact checks. Never records recognized text."""
import cv2
import numpy as np
from PIL import Image
from scripts.report_phase45 import collect
from scripts.prepare_phase45 import BASE, OUT, write


def inspect(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((512, 512)))
    # Small, aligned bright regions are possible scanner annotations.
    n, _, stats, _ = cv2.connectedComponentsWithStats((gray > 175).astype("uint8"))
    x,y,w,h,area = stats[1:].T
    small = (w >= 2) & (w < 20) & (h >= 4) & (h < 20) & (area > 5)
    margin = (y < 95) | (y > 410) | (x < 80) | (x > 430)
    count = np.bincount(y[small & margin] // 12)
    return int(count.max(initial=0))


if __name__ == "__main__":
    output = []
    seen = {}
    for r in collect():
        if r["status"] == "excluded":
            continue
        if r["sha256"] not in seen:
            seen[r["sha256"]] = inspect(BASE / r["file"])
        output.append(dict(id=r["id"], aligned_marks=seen[r["sha256"]],
                           overlay="possible" if seen[r["sha256"]] >= 4 else "unresolved"))
    write(OUT / "overlay.csv", output)
