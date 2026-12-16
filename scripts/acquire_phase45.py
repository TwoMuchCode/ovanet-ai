"""Download only public archives for private local review. No credentials."""
from pathlib import Path
import hashlib
import zipfile
import requests

ROOT = Path(__file__).resolve().parents[1] / "data/raw/phase45"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
SOURCES = {
    "Hospital": "https://data.mendeley.com/public-files/datasets/jps36d9fn9/files/a9ea835e-7bf8-4b9d-b6d4-436e0058f6b5/file_downloaded",
    "Original": KAGGLE + "anaghachoudhari/pcos-detection-using-ultrasound-images",
    "XAI": KAGGLE + "ibadeus/pcos-xai-ultrasound-dataset",
}


CHECKSUMS = {
    "Original": "4ff922f946b3b8de7e379e3daeb63f284dcc046988cadd308f3f2f84613496c9",
    "Hospital": "a8f6e2403e7a7e57ff8ea21df07db7557cd0c524db590761db1df1dde2df54ca",
    "XAI": "c99cc42bfc24e2298674c30c9e4c5025603a4915e6c5f83e2511061cd2bdb764",
}


def fetch(name):
    out = ROOT / (name + ".zip")
    if out.exists():
        if hashlib.sha256(out.read_bytes()).hexdigest() != CHECKSUMS[name]:
            raise ValueError("Changed archive")
        return
    with requests.get(SOURCES[name], timeout=180, stream=True) as res:
        print(name, res.status_code, res.headers.get("Content-Type"), flush=True)
        res.raise_for_status()
        if "text/" in res.headers.get("Content-Type", ""):
            return
        content = res.content
    digest = hashlib.sha256(content).hexdigest()
    if digest != CHECKSUMS[name]:
        raise ValueError("Archive checksum mismatch")
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(content)) as z:
        print(name, len(z.infolist()), digest, flush=True)
    with out.open("xb") as handle:
        handle.write(content)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for name in SOURCES:
        try:
            fetch(name)
        except requests.RequestException as exc:
            print(name, type(exc).__name__)
