"""Embed only three approved assets in a self-contained offline case study."""
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / ".local" / "portfolio"


def render(digest, narrated=False):
    name = "OvaNet-Narrated.mp4" if narrated else "OvaNet.mp4"
    movie = (LOCAL / name).read_bytes()
    if sha256(movie).hexdigest() != digest.lower():
        raise ValueError("Review the video and supply its full SHA256 before packaging.")
    docs = ROOT / "docs" / "portfolio"
    html = (docs / "template.html").read_text("utf8")
    if narrated:
        html = html.replace("silent, captioned", "AI-narrated, captioned")
    for key, content in {
        "movie": movie,
        "cover": (docs / "overview.jpg").read_bytes(),
        "logo": (ROOT / "frontend/public/brand/ovanet-lockup.svg").read_bytes(),
    }.items():
        html = html.replace("{{" + key + "}}", b64encode(content).decode("ascii"))
    return html


if __name__ == "__main__":
    output = LOCAL / "OvaNet.html"
    output.write_text(render(sys.argv[1], "--narrated" in sys.argv[2:]), encoding="utf8")
    print(output)
