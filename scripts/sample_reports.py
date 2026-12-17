"""Run python -m scripts.sample_reports from the repository root."""
from pathlib import Path
from io import BytesIO

from scripts.synthetic import structured_texture
import numpy as np
from PIL import Image

from ovanet.assessment import checklist, evidence, snapshot
from ovanet.checklist import evaluate_checklist
from ovanet.contracts import ClinicalInput
from ovanet.report import comparison_report, report
from ovanet.uploads import analyze_upload


def samples():
    items = []
    for seed in (7, 8):
        buf = BytesIO()
        pixels = np.random.default_rng(seed).integers(0, 256, (256, 384), dtype=np.uint8)
        Image.fromarray(structured_texture(pixels)).save(buf, format="PNG")
        scan = analyze_upload(buf.getvalue())
        data = snapshot(scan.result, scan=scan)
        data["warnings"].insert(0, "Synthetic texture fixture for layout testing only. No patient data.")
        items.append((data, evidence(scan)))
    (a, left), (b, right) = items
    clinical = ClinicalInput(age=16, years_since_menarche=3, reproductive_age=None,
                             cycle_irregular=True, hyperandrogenism=False, professional_pcom=None)
    b["clinical"] = checklist(clinical, evaluate_checklist(clinical))
    yield "short", report(a)
    yield "full", report(b, right)
    yield "comparison", comparison_report(a, b, left, right)
    b["warnings"] += [f"Pagination test {i}. " + "Synthetic warning text. " * 6 for i in range(30)]
    yield "long", report(b, right)


if __name__ == "__main__":
    folder = Path(".local/samples")
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in samples():
        (folder / (name + ".pdf")).write_bytes(content)
