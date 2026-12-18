"""Report dev publication risks without printing file contents. Stage only the reviewed offline film."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Locked to the verified standalone page, including its film, artwork, captions and transcript.
PAGE_DIGEST = "60a12ed945dd5e3fb53067e98e828372ee3857967a7a0f058cbbabe5e922ac4a"
TOKEN = re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
                   rb"gh[pousr]_[A-Za-z0-9]{36,}|AKIA[A-Z0-9]{16}|"
                   rb"github_pat_[A-Za-z0-9_]{50,}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def classify(name):
    path = Path(name.lower())
    if (".local" in path.parts or path.name.startswith(".env") or
            path.suffix in {".pem", ".key", ".zip", ".rar", ".xlsx", ".db", ".sqlite", ".sqlite3", ".pdf"}):
        return "restricted paths"
    if path.parts[0] == "data":
        return "dataset " + path.suffix
    if path.suffix in {".joblib", ".pt", ".pth", ".onnx"}:
        return "model artifacts"
    if path.suffix == ".csv":
        return "other tables"
    if path.suffix in {".jpg", ".png", ".webp", ".jpeg", ".mp4"}:
        return "other media"
    return None


def audit():
    if git("branch", "--show-current").strip() != b"dev":
        raise RuntimeError("Run only on dev")
    history = git("log", "--format=", "--name-only", "dev").decode().splitlines()
    current = git("ls-files").decode().splitlines()
    for label, paths in [("Index", current), ("Reachable dev history", history)]:
        counts = Counter(classify(p) for p in set(paths) if p)
        counts.pop(None, None)
        print(label, dict(counts))
    # Examine historical blobs, including earlier versions of files no longer in the tree.
    ids = git("rev-list", "--objects", "--no-object-names", "dev")
    sizes = subprocess.check_output(["git", "cat-file", "--batch-check"], input=ids, cwd=ROOT)
    blobs = [line.split() for line in sizes.splitlines() if b" blob " in line]
    hits = skipped = 0
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        for oid, _, size in blobs:
            if int(size) > 8_000_000:
                skipped += 1
                continue
            reader.stdin.write(oid + b"\n")
            reader.stdin.flush()
            header = reader.stdout.readline().split()
            if header != [oid, b"blob", size]:
                raise RuntimeError("Incomplete Git scan")
            body = reader.stdout.read(int(size))
            if reader.stdout.read(1) != b"\n":
                raise RuntimeError("Incomplete blob")
            hits += bool(TOKEN.search(body))
        reader.stdin.close()
        if reader.wait():
            raise RuntimeError("Git inspection failed")
    print("Historical blobs", len(blobs), "skipped", skipped, "selected token-pattern hits", hits)
    print("Repository stays private pending data, history and license review.")


def stage(source, directory):
    content = source.read_bytes()
    if sha256(content).hexdigest() != PAGE_DIGEST:
        raise ValueError("Unexpected showcase bytes. Review before changing the approved digest.")
    if directory.is_symlink():
        raise ValueError("Use a dedicated directory")
    directory.mkdir(parents=True, exist_ok=True)
    page = directory / "index.html"
    if list(directory.iterdir()):
        if (set(directory.iterdir()) != {page} or page.is_symlink()
                or not page.is_file() or page.read_bytes() != content):
            raise ValueError("Destination has unexpected contents")
    else:
        with page.open("xb") as handle:
            handle.write(content)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    audit()
    if args.stage:
        print(stage(ROOT / ".local/portfolio/OvaNet.html", ROOT / ".local/showcase"))
