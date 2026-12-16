"""Local archive builder. No network calls, uploads or automatic clearance."""
import csv
from zipfile import ZipFile, ZIP_DEFLATED
from .prepare import PACK, HOME, ROOT, sha, verify

LICENSE = """PCOSGen updated Auto-PCOS train and test
Palak Handa, Anushka Saini, Siddhant Dutta, Harsh Pathak, Nishi Choudhary,
Nidhi Goel and Jasdeep Kaur Dhanao. CC BY 4.0
https://doi.org/10.5281/zenodo.14592001
https://doi.org/10.5281/zenodo.14591782
https://creativecommons.org/licenses/by/4.0/
Selected, renamed, grouped and converted into derived measurements and embeddings.
No affiliation or endorsement. Patient independence and de-identification are unverified.
Private local use. Do not transfer without clearance.
"""


def cleared(frame, path):
    if not path.exists():
        return False
    with path.open(newline="",encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return (len(rows)==len(frame) and {(r["key"],r["sha256"]) for r in rows} ==
            set(zip(frame.key,frame.sha256)) and all(r["cloud_rights"]=="YES" and
            r["identifier_review"]=="CLEAR" for r in rows))


def build(images=False):
    d = verify()
    review = HOME/"review.csv"
    if not review.exists():
        d[["key","sha256"]].assign(cloud_rights="",identifier_review="").to_csv(review,index=False)
    if images and not cleared(d,review):
        raise ValueError("Image export blocked. Review every image and the rights for cloud use.")
    out = HOME/("OvaNet46-reviewed-images.zip" if images else "OvaNet46-private-features.zip")
    files = [ROOT/"scripts/phase46"/(n+".py") for n in
             ("__init__","prepare","features","train","report","guard","inference")]
    files.extend([PACK/"manifest.csv",PACK/"manifest.sha256"])
    if images:
        files.extend(PACK/(k+".jpg") for k in d.key)
    else:
        files.extend(HOME/"features-v1"/n for n in
                     ("resnet18.npz","efficientnet_b0.npz","classical.npz","manifest.sha256"))
    checks = {}
    with ZipFile(out,"x",compression=ZIP_DEFLATED) as z:
        for f in files:
            data = f.read_bytes()
            name = f.relative_to(ROOT).as_posix()
            z.writestr(name,data)
            checks[name] = sha(data)
        z.writestr("SOURCE.txt",LICENSE)
        z.writestr("CHECKS.txt","".join(h+"  "+k+"\n" for k,h in checks.items()))
    print(out.name,sha(out.read_bytes()))


if __name__=="__main__":
    import sys
    build("--reviewed-images" in sys.argv)
