"""
ovanet/longitudinal.py

Real C7 implementation: rule-based comparison between two analysis results.
Rule S2: if the two images aren't genuinely the same patient, caller must set is_demo_pair=True.
"""

from ovanet.contracts import LongitudinalResult

TREND_MARGIN = 5.0  # risk-score points; change smaller than this = STABLE


def compare(visit_a_result, visit_b_result, is_demo_pair: bool = True) -> LongitudinalResult:
    score_a = visit_a_result.fusion.risk_score
    score_b = visit_b_result.fusion.risk_score
    delta_score = score_b - score_a

    follicles_a = len(visit_a_result.vision.follicles)
    follicles_b = len(visit_b_result.vision.follicles)
    delta_follicles = follicles_b - follicles_a

    if abs(delta_score) < TREND_MARGIN:
        trend = "STABLE"
    elif delta_score > 0:
        trend = "WORSENING"
    else:
        trend = "IMPROVING"

    report_text = (
        f"Model score changed from {score_a:.1f} to {score_b:.1f} "
        f"({delta_score:+.1f} points). Legacy candidates changed from {follicles_a} to {follicles_b}. "
        "The five-point display threshold is experimental. Differences in scan settings can "
        "change both outputs. No clinical progression can be inferred."
    )

    return LongitudinalResult(
        trend=trend,
        deltas={"risk_score": delta_score, "follicle_count": delta_follicles},
        report_text=report_text,
        is_demo_pair=is_demo_pair,
    )