"""Create the offline short-film presentation with a reviewed MP4 and fixed assets."""
from base64 import b64encode
from html import escape
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def render(digest):
    work = ROOT / ".local/film"
    movie = (ROOT / ".local/portfolio/Behind-the-Score.mp4").read_bytes()
    if sha256(movie).hexdigest() != digest.lower():
        raise ValueError("Review the new cut before exporting. SHA256 mismatch.")
    text = (ROOT / "docs/portfolio/film.html").read_text("utf8")
    captions = (work / "film.vtt").read_text("utf8")
    lines = [" ".join(block.splitlines()[1:]) for block in captions.strip().split("\n\n")[1:]]
    if not lines:
        raise ValueError("Missing transcript")
    paragraphs = " ".join(lines).split(". ")
    transcript = "".join("<p>" + escape(". ".join(paragraphs[i:i+4]).rstrip(".")) + ".</p>"
                         for i in range(0,len(paragraphs),4))
    for key, data in {
        "logo": (ROOT / "frontend/public/brand/ovanet-lockup.svg").read_bytes(),
        "poster": (work / "previews" / "still-title.jpg").read_bytes(),
        "captions": captions.encode(),
        "movie": movie,
    }.items():
        text = text.replace("{{"+key+"}}",b64encode(data).decode("ascii"))
    return text.replace("{{transcript}}", transcript)


if __name__ == "__main__":
    out = ROOT / ".local/portfolio/OvaNet.html"
    page = render(sys.argv[1])
    if out.exists() and "Behind the Score | An OvaNet short film" not in out.read_text("utf8"):
        backup = out.with_name("OvaNet-Walkthrough.html")
        if backup.exists() and backup.read_bytes() != out.read_bytes():
            raise FileExistsError("Back up the current page before exporting.")
        backup.write_bytes(out.read_bytes())
    out.write_text(page, encoding="utf8")
