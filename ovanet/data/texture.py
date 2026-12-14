"""Single input path for future texture experiments and inference."""
from io import BytesIO

import numpy as np
from PIL import Image

from ovanet.detector import estimate_ovary_mask
from ovanet.fusion.features import RADIOMICS_COLS
from ovanet.preprocessing import preprocess
from ovanet.radiomics import extract

VERSION = "sector-texture-1"


def texture_vector(encoded: bytes) -> np.ndarray:
    """Accept identical encoded bytes from a dataset file or an uploaded scan."""
    with Image.open(BytesIO(encoded), formats=["JPEG", "PNG"]) as image:
        prep = preprocess(np.asarray(image.convert("L")))
    rad = extract(prep.raw, mask=estimate_ovary_mask(prep.raw))
    return np.array([getattr(rad, name[4:]) for name in RADIOMICS_COLS], dtype=np.float32)
