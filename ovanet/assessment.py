"""Versioned, JSON-safe report snapshots. No inference or persistence here."""
from dataclasses import asdict
from datetime import datetime, timezone
from io import BytesIO
import json
from uuid import uuid4

import numpy as np
from PIL import Image

from ovanet.visualization import draw_follicle_overlay, draw_graph_overlay, region_view

SCHEMA = 1
LIMITS = [
    "Experimental research prototype. Scores are not clinical probabilities or a diagnosis.",
    "Image dimensions alone separated the original dataset labels. Acquisition settings can influence results.",
    "The mask estimates a scan region, not an anatomical boundary. Candidate spots are unverified.",
    "The model lacks clinical validation. A qualified professional should review the original images and history.",
]
VIEWS = {
    "original": ("Original scan", "Source aspect ratio preserved. Check for identifying text."),
    "enhanced": ("Enhanced view", "Local contrast enhancement on the 256 x 256 processing grid."),
    "region": ("Estimated scan region", "Violet marks the estimated scan area, not an ovary outline."),
    "candidates": ("Viewer candidates", "Orange circles mark candidate spots. Numbers are identifiers."),
    "graph": ("Spatial graph", "Yellow centers and blue proximity links. Thicker means greater weight."),
}
LABELS = {
    "rad_mean": "Mean intensity", "rad_std": "Intensity spread", "rad_entropy": "Entropy",
    "rad_glcm_contrast": "Texture contrast", "rad_glcm_homogeneity": "Texture homogeneity",
    "graph_n_follicles": "Candidate count", "graph_mean_nn_dist_rel": "Mean neighbor distance (rel.)",
    "graph_std_nn_dist_rel": "Neighbor distance SD (rel.)", "graph_mean_degree": "Mean connections",
    "graph_clustering_coeff": "Clustering coefficient", "graph_peripheral_index": "Peripheral index",
    "graph_size_cv": "Area variation (CV)", "graph_follicle_area_fraction": "Candidate area fraction",
}


def identity():
    uid = uuid4()
    return dict(id=str(uid), ref="OVA-" + uid.hex[:12].upper(),
                created=datetime.now(timezone.utc).isoformat(timespec="microseconds"))


def checklist(clinical, review):
    def answer(value):
        return "Unknown" if value is None else "Yes" if value else "No"

    fields = {"Age (years)": clinical.age, "Years since first period": clinical.years_since_menarche,
              "Reproductive stage": answer(clinical.reproductive_age),
              "Irregular cycles": answer(clinical.cycle_irregular),
              "Clinician-assessed androgen excess": answer(clinical.hyperandrogenism)}
    if review["adult_context"]:
        fields["Professional ultrasound finding (PCOM)"] = answer(clinical.professional_pcom)
    return dict(fields=fields, notes=[review["summary"], *review["notes"], review["disclaimer"]])


def snapshot(result, *, scan=None, key=None, clinical=None, display_count=None):
    fusion = result.fusion
    viewer = scan.candidates.follicles if scan is not None else []
    measures = {"Viewer candidates": len(viewer) if scan is not None else display_count}
    if scan is not None:
        measures.update({"Mean area (px²)": np.mean([f.area_px for f in viewer]) if viewer else None,
                         "Mean radius (px)": np.mean([f.eq_radius_px for f in viewer]) if viewer else None,
                         "Graph links": len(scan.graph.edges) if len(viewer) >= 3 else None})
    data = dict(**(key or identity()), schema=SCHEMA, model=fusion.model_version,
                scoring=result.detector_version, viewer="e9d9555" if scan is not None or display_count is not None else None,
                preprocessing="BGR-gray/area256/bilateral-CLAHE-v1", score=fusion.risk_score, band=fusion.band,
                quality=asdict(result.quality), warnings=list(dict.fromkeys(result.warnings)),
                inputs=[list(row) for row in fusion.inputs], family=fusion.family_attribution,
                scoring_count=result.graph.n, measures=measures, clinical=clinical,
                candidates=[asdict(f) for f in viewer], limitations=LIMITS)
    return json.loads(json.dumps(data, allow_nan=False, default=lambda x: x.item()))


def evidence(scan):
    raw, view = scan.prep.raw, scan.candidates
    images = [Image.fromarray(scan.original), Image.fromarray((scan.prep.enh * 255).round().astype("uint8")),
              Image.fromarray(region_view(raw, view.ovary_mask)),
              draw_follicle_overlay(raw, view.follicles), draw_graph_overlay(raw, view.follicles, scan.graph)]
    output = {}
    for name, image in zip(VIEWS, images):
        stream = BytesIO()
        image.save(stream, format="PNG")
        output[name] = stream.getvalue()
    return output


def comparison(a, b):
    if a["id"] == b["id"]:
        raise ValueError("Choose two different records.")
    keys = ["schema", "model", "preprocessing", "scoring", "viewer"]
    mismatch = [k for k in keys if not a.get(k) or a.get(k) != b.get(k)]
    if [r[0] for r in a["inputs"]] != [r[0] for r in b["inputs"]]:
        mismatch.append("feature definitions")

    def values(s):
        rows = {"Model score": s["score"], "Scoring candidates": s["scoring_count"], **s["measures"]}
        for name, value, term in s["inputs"]:
            label = LABELS.get(name, name)
            if name != "graph_n_follicles":
                rows[label] = value
            rows["Term / " + label] = term
        return rows

    left, right = values(a), values(b)
    rows = []
    for label in dict.fromkeys([*left, *right]):
        x, y = left.get(label), right.get(label)
        delta = None if mismatch or x is None or y is None else y - x
        rows.append((label, x, y, delta))
    return mismatch, rows
