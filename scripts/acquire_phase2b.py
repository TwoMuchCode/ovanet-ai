import argparse
import hashlib
import json
from io import BytesIO
from zipfile import ZipFile, BadZipFile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1] / "data/raw/phase2b"
TEL = "https://dataverse.telkomuniversity.ac.id/api"
RECORDS = {"train": ("14592001", "19871bda5f28ab402c6facf82c367b9f"),
           "test": ("14591782", "e7b8c690c542c5a5e31b05f8e731fc1a")}


def fetch(url, name, expected, algo="md5"):
    path = ROOT / name
    if path.exists():
        data = path.read_bytes()
    else:
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        data = response.content
    if hashlib.new(algo, data).hexdigest() != expected.lower():
        raise ValueError(f"Checksum mismatch for {name}")
    if not path.exists():
        with path.open("xb") as out:
            out.write(data)
    return hashlib.sha256(data).hexdigest()


def zen(kind):
    record, checksum = RECORDS[kind]
    url = f"https://zenodo.org/records/{record}/files/updated%20{kind}%20dataset.zip?download=1"
    print(kind, fetch(url, kind + ".zip", checksum), flush=True)


def telkom():
    url = TEL + "/datasets/:persistentId/?persistentId=doi:10.34820/FK2/QVCP6V"
    cached = ROOT / "telkom.json"
    if cached.exists():
        meta = json.loads(cached.read_text(encoding="utf8"))
    else:
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        meta = response.json()["data"]["latestVersion"]
    if meta["license"] != "CC0" or any(f["restricted"] for f in meta["files"]):
        raise ValueError("Review changed access terms")
    if meta["versionNumber"] != 1 or meta["versionMinorNumber"] != 0:
        raise ValueError("Review new Telkom version")
    if not cached.exists():
        cached.write_text(json.dumps(meta), encoding="utf8")

    # Prefer the persistent identifier bulk endpoint. Write only verified JPEGs by numeric ID.
    lookup = {f["dataFile"]["checksum"]["value"]: str(int(f["dataFile"]["id"]))
              for f in meta["files"]}
    if any(not (ROOT / name).exists() for name in lookup.values()):
        try:
            response = requests.get(TEL + "/access/dataset/:persistentId?persistentId=doi:10.34820/FK2/QVCP6V",
                                    timeout=150)
            response.raise_for_status()
            with ZipFile(BytesIO(response.content)) as archive:
                for info in archive.infolist():
                    if info.filename.lower().endswith(".jpg"):
                        data = archive.read(info)
                        path = ROOT / lookup[hashlib.md5(data).hexdigest()]
                        if not path.exists():
                            with path.open("xb") as out:
                                out.write(data)
        except (requests.RequestException, BadZipFile) as error:
            print("Retrying individual files", error)

    def download(entry):
        f = entry["dataFile"]
        check = f["checksum"]
        name = str(int(f["id"]))
        return fetch(TEL + "/access/datafile/" + name, name, check["value"],
                     check["type"].lower().replace("-", ""))

    failed = []
    with ThreadPoolExecutor(4) as pool:
        jobs = [(entry["dataFile"]["id"], pool.submit(download, entry)) for entry in meta["files"]]
        for file_id, job in jobs:
            try:
                job.result()
            except requests.RequestException as error:
                print(file_id, error, flush=True)
                failed.append(file_id)
    print("Telkom verified", len(jobs) - len(failed), "of", len(jobs))
    if failed:
        raise SystemExit("Incomplete Telkom download. Re-run --source telkom to resume.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["pcosgen", "telkom", "both"], default="both")
    source = parser.parse_args().source
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(zen, k) for k in RECORDS] if source != "telkom" else []
        if source != "pcosgen":
            jobs.append(pool.submit(telkom))
        for job in jobs:
            job.result()
