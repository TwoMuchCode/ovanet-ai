"""Short-lived analysis results for the single-worker local web app."""
from base64 import b64encode
from threading import Lock, Timer

from ovanet.assessment import LABELS, VIEWS, evidence, snapshot
from ovanet.uploads import analyze_upload


class Workbench:
    def __init__(self):
        self.lock = Lock()
        self.items = {}

    def analyze(self, content):
        scan = analyze_upload(content)
        record = snapshot(scan.result, scan=scan)
        images = evidence(scan)
        uid = record["id"]
        with self.lock:
            if len(self.items) >= 4:
                self.items.pop(next(iter(self.items)))
            self.items[uid] = record, images
        expiry = Timer(1800, self.discard, args=(uid,))
        expiry.daemon = True
        expiry.start()
        return display(record, images)

    def get(self, uid):
        with self.lock:
            return self.items.get(uid)

    def discard(self, uid):
        with self.lock:
            self.items.pop(uid, None)


def display(record, images):
    return dict(record=record, views=VIEWS, labels=LABELS,
                images={k: "data:image/png;base64," + b64encode(v).decode("ascii")
                        for k, v in images.items()})
