"""
ovanet/pipeline.py

Real end-to-end analyze() function, replacing mocks entirely.
Orchestrates C1 -> C2 (via analyze_vision) -> C3 -> C4 -> C6.
"""

import cv2
import time
import numpy as np

from ovanet.detector import DetectorVersion, detect_follicles
from ovanet.preprocessing import preprocess
from ovanet.vision.infer import analyze_vision
from ovanet.radiomics import extract
from ovanet.graph import build_graph
from ovanet.fusion.model import predict as fusion_predict
from ovanet.contracts import AnalysisResult, GRAPH_STAT_NAMES, PreprocessResult


def analyze(image: np.ndarray, clinical=None) -> AnalysisResult:
    return analyze_preprocessed(preprocess(image))


def analyze_fusion_v2_legacy(encoded: bytes) -> AnalysisResult:
    """Opt-in historical replay. Uses the original BGR decode and detector.

    This reproduces feature generation, without validating anatomical accuracy.
    """
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR) if encoded else None
    if image is None:
        raise ValueError("Unreadable image")
    return legacy_from_preprocessed(preprocess(image))


def legacy_from_preprocessed(prep: PreprocessResult) -> AnalysisResult:
    start = time.time()
    vision = detect_follicles(prep.raw, enh=prep.enh, version=DetectorVersion.FUSION_V2_8EAA328)
    result = _assemble(prep, vision, start)
    result.detector_version = "8eaa328"
    result.warnings.append("Experimental Fusion V2 replay (8eaa328). Unvalidated follicle estimates.")
    return result


def analyze_preprocessed(prep: PreprocessResult) -> AnalysisResult:
    start = time.time()
    return _assemble(prep, analyze_vision(prep), start)


def _assemble(prep, vision, t0) -> AnalysisResult:
    """Use the same preprocessing result for display and inference."""
    warnings = []

    if not prep.quality.ok:
        warnings.extend(prep.quality.reasons)

    radiomics = extract(prep.raw, mask=vision.ovary_mask)
    graph = build_graph(vision.follicles, vision.ovary_mask)

    feature_dict = {
        "rad_mean": radiomics.mean, "rad_std": radiomics.std, "rad_entropy": radiomics.entropy,
        "rad_glcm_contrast": radiomics.glcm_contrast, "rad_glcm_homogeneity": radiomics.glcm_homogeneity,
    }
    for name in GRAPH_STAT_NAMES:
        feature_dict[f"graph_{name}"] = graph.stats[name]
    # e_gnn deliberately NOT included -- no final GCN is trained (issue E),
    # and fusion-v2 was trained on radiomics+graph only (see fusion/features.py).

    warnings.extend(vision.warnings)
    fusion = fusion_predict(feature_dict)

    return AnalysisResult(
        quality=prep.quality,
        vision=vision,
        radiomics=radiomics,
        graph=graph,
        fusion=fusion,
        timings={"total_s": time.time() - t0},
        warnings=warnings,
        is_mock=False,
    )
