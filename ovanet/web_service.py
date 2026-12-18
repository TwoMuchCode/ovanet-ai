"""Short-lived analysis results for the single-worker local web app."""
from base64 import b64encode
from io import BytesIO
from threading import Lock, Timer

from ovanet.assessment import LABELS, VIEWS, evidence, snapshot
from ovanet.uploads import analyze_upload
from ovanet.outline import boundaries, outlines
from ovanet.visualization import draw_follicle_overlay


class Workbench:
    def __init__(self):
        self.lock = Lock()
        self.items = {}

    def analyze(self, content):
        scan = analyze_upload(content)
        record = snapshot(scan.result, scan=scan)
        images = evidence(scan)
        scoring = BytesIO()
        draw_follicle_overlay(scan.prep.raw, scan.result.vision.follicles).save(scoring, format="PNG")
        uid = record["id"]
        expiry = Timer(1800, self.discard, args=(uid,))
        expiry.daemon = True
        with self.lock:
            if len(self.items) >= 4:
                _, oldest = self.items.pop(next(iter(self.items)))
                oldest.cancel()
            self.items[uid] = (record, images), expiry
            expiry.start()
        # Existing report and storage schemas keep the five established views.
        detail = display(record, dict(images, scoring=scoring.getvalue()))
        detail["outlines"] = boundaries(outlines(scan.prep.raw, scan.candidates.ovary_mask))
        return detail

    def get(self, uid):
        with self.lock:
            entry = self.items.get(uid)
            return entry[0] if entry else None

    def discard(self, uid):
        with self.lock:
            entry = self.items.pop(uid, None)
            if entry:
                entry[1].cancel()


def display(record, images):
    views = dict(VIEWS)
    if "scoring" in images:
        views["scoring"] = ("Scoring detector", "Legacy Fusion V2 candidates. The viewer uses a different detector.")
    return dict(record=record, views=views, labels=LABELS,
                images={k: "data:image/png;base64," + b64encode(v).decode("ascii")
                        for k, v in images.items()})
