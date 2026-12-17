"""Upload boundaries for the website. Thresholds are engineering heuristics."""
from dataclasses import dataclass
from io import BytesIO
import time

import cv2
import numpy as np
from PIL import Image

from ovanet.contracts import AnalysisResult, PreprocessResult, VisionResult, GraphResult
from ovanet.detector import detect_follicles
from ovanet.graph import build_graph
from ovanet.input_quality import rejection_reason
from ovanet.pipeline import legacy_from_preprocessed
from ovanet.preprocessing import preprocess

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 12_000_000


class UploadError(ValueError):
    pass


@dataclass
class Scan:
    original: np.ndarray
    prep: PreprocessResult
    result: AnalysisResult
    candidates: VisionResult
    graph: GraphResult


def decode(content):
    if not content:
        raise UploadError("The upload is empty. Choose a PNG or JPEG scan.")
    if len(content) > MAX_BYTES:
        raise UploadError("File exceeds 10 MiB. Export a smaller scan.")
    try:
        with Image.open(BytesIO(content), formats=["PNG", "JPEG"]) as source:
            w, h = source.size
            if source.format == "PNG" and content[24:25] != b"\x08":
                raise UploadError("Use an 8-bit PNG export for consistent grayscale measurements.")
            if min(w, h) < 128 or w * h > MAX_PIXELS or max(w, h) > 8192:
                raise UploadError("Use at least 128 pixels per side, at most 8192 per side and 12 megapixels.")
            if getattr(source, "is_animated", False) or source.mode not in ("RGB", "L", "RGBA", "P"):
                raise UploadError("Use a single 8-bit grayscale or RGB scan.")
            source.verify()
        with Image.open(BytesIO(content)) as source:
            source.load()
            if source.mode == "RGBA" or "transparency" in source.info:
                if source.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                    raise UploadError("Transparent images are unsupported. Export an opaque scan.")
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (h, w):
            raise UploadError("Invalid image or orientation. Re-export with the orientation applied.")
    except UploadError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, cv2.error) as exc:
        raise UploadError("Please upload a readable PNG or JPEG image.") from exc
    return image


def screen(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean, spread = cv2.meanStdDev(gray)
    mean, spread = mean.item(), spread.item()
    if mean < 5 or mean > 250:
        raise UploadError("The image is extremely dark or bright. Choose a better exposure.")
    if spread < 3:
        raise UploadError("The image is blank or nearly uniform.")
    if np.count_nonzero(cv2.calcHist([gray], [0], None, [256], [0, 256])) < 8:
        raise UploadError("Too few gray levels for texture analysis. Avoid masks or drawings.")
    small = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    colorful = (np.ptp(small, axis=2) > 40).mean()
    if colorful > 0.25:
        raise UploadError("Extensive color is unsupported. Choose a grayscale B-mode scan.")
    prep = preprocess(image)
    if prep.quality.blur_var < 2:
        raise UploadError("Too little sharp detail. Choose a clearer scan.")
    if min(gray.shape) < 256:
        prep.quality.reasons.append("Low resolution. Resizing may affect measurements.")
    if mean < 20 or mean > 225 or spread < 12:
        prep.quality.reasons.append("Limited exposure or contrast. Review image quality.")
    if colorful > 0.02:
        prep.quality.reasons.append("Color overlays may influence the score.")
    prep.quality.ok = not prep.quality.reasons
    return prep


def reject_flat_graphics(image):
    """Catch smooth ramps and flat UI fills before scoring, without altering pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    curvature = np.abs(cv2.Laplacian(small, cv2.CV_32F))
    if small.std() > 15 and (curvature >= 6).mean() < .05:
        raise UploadError("Too little local detail for scoring. Choose a clear ultrasound scan.")
    foreground = gray[gray > 12]
    if foreground.size and np.bincount(foreground).max() > .55 * foreground.size:
        raise UploadError("Large flat fills resemble a graphic. Upload the original grayscale scan.")


def analyze_upload(content):
    start = time.perf_counter()
    image = decode(content)
    prep = screen(image)
    reject_flat_graphics(image)
    problem = rejection_reason(image)
    if problem:
        raise UploadError(problem)
    candidates = detect_follicles(prep.raw, enh=prep.enh)
    graph = build_graph(candidates.follicles, candidates.ovary_mask)
    result = legacy_from_preprocessed(prep)
    result.timings["total_s"] = time.perf_counter() - start
    return Scan(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), prep, result, candidates, graph)
