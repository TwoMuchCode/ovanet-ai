"""Source transfer probe only. Fixed fold-3 models, no fitting or cutoff changes.

Compare PCO vs Normal folder agreement on readable frames. Keep Dominant_Follicle
separate. Website bands are reported separately with all rejections retained.
"""
import json
import re
import subprocess
import argparse

import cv2
import imagehash
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.special import expit
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch import nn

from ovanet.uploads import analyze_upload, UploadError
from scripts.phase46.features import prepare, tensor
from scripts.phase46.inference import Predictor
from scripts.phase46.prepare import HOME, PACK, verify, sha

BASE = HOME.parent/"phase53"
DIGEST = "438ee9602771aeae20870dff818fa1718fa1e3604588cff9a22acb9a1f0ae527"


def source():
    rar = BASE/"ovarian.rar"
    if sha(rar.read_bytes()) != DIGEST:
        raise ValueError("Unverified source archive")
    names = subprocess.check_output(["tar", "-tf", str(rar)]).decode().splitlines()
    names = sorted(n for n in names if n.lower().endswith(".jpg"))
    if len(set(names)) != 301 or len(names) != 301:
        raise ValueError("Unexpected image count")
    for name in names:
        if not re.fullmatch(r"(Normal|Dominant_Follicle|PCO)/[\w .()-]+\.jpg", name):
            raise ValueError("Unexpected member name")
        data = subprocess.check_output(["tar", "-xOf", str(rar), name])
        yield name.split("/")[0], data


def score_rows(images):
    previous = Predictor(HOME/"stress-v1", "efficientnet_b0", 3)
    flip, scale = joblib.load(BASE/"appearance-v1/flip-logistic-v1-3.joblib")
    folder = BASE/"partial-v1"
    cfg = json.loads((folder/"partial-3.json").read_text())
    from copy import deepcopy
    partial = nn.Sequential(deepcopy(previous.net.features[-1]), nn.AdaptiveAvgPool2d(1),
                            nn.Flatten(), nn.Linear(1280, 1))
    partial.load_state_dict(torch.load(folder/"partial-3.pt", map_location="cpu", weights_only=True))
    partial.eval()
    with torch.no_grad():
        for i in range(0, len(images), 12):
            x = tensor(images[i:i+12])
            maps = previous.net.features[:-1](x)
            original = previous.net.avgpool(previous.net.features[-1](maps)).flatten(1)
            average = (original + previous.net(x.flip(3))).numpy()/2
            values = {}
            for name, z, config in [
                ("previous", previous.model(original).flatten().numpy(), previous.cfg),
                ("flip", flip.decision_function(average), scale),
                ("partial", partial(maps).flatten().numpy(), cfg),
            ]:
                p = expit(z*config["slope"] + config["offset"])
                values[name] = (p >= config["cut"]).astype(int)
                values[name+"_score"] = p
            yield pd.DataFrame(values)


def run():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    reference = pd.read_csv(HOME.parent/"validation_collection/08_Research_Results/Original.csv",
                            dtype={"phash": str})
    training = reference[reference.split == "train"]
    cohort = verify(PACK)
    known = set(cohort.sha256) | set(training.sha256)
    hashes = [int(v,16) for v in training.phash.dropna().unique()]
    for key in cohort.key:
        with Image.open(PACK/(key+".jpg")) as image:
            hashes.append(int(str(imagehash.phash(image)),16))
    rows, images, seen = [], [], []
    for category, data in source():
        a = cv2.imdecode(np.frombuffer(data, np.uint8), 0)
        digest = sha(data)
        h = int(str(imagehash.phash(Image.fromarray(a))),16)
        try:
            result = analyze_upload(data).result.fusion
            band = result.band
        except UploadError:
            band = "Rejected"
        rows.append(dict(category=category, sha256=digest, exact=digest in known,
                         close=min((h ^ other).bit_count() for other in hashes),
                         within=min(((h ^ other).bit_count() for other in seen), default=64),
                         band=band, width=a.shape[1], height=a.shape[0]))
        seen.append(h)
        images.append(prepare(a))
    df = pd.concat([pd.DataFrame(rows), pd.concat(score_rows(images), ignore_index=True)], axis=1)
    out = BASE/"external-v1"
    out.mkdir(exist_ok=False)
    df.to_csv(out/"records.csv", index=False)
    print(len(training), df.sha256.nunique(), df.exact.sum(), (df.close<=10).sum(),
          (df.within<=10).sum(), df.groupby(["width","height"]).size().nlargest(3))
    print(pd.crosstab(df.category,df.band))
    results = []
    for model in ("previous","flip","partial"):
        subset = df[df.category.isin(["PCO", "Normal"])]
        y = subset.category.eq("PCO")
        tn,fp,fn,tp = confusion_matrix(y, subset[model]).ravel()
        results.append(dict(model=model, tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tp+tn)/len(y),
                            sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                            auc=roc_auc_score(y,subset[model+"_score"]),
                            dominant_above=int(df.loc[df.category=="Dominant_Follicle",model].sum())))
    pd.DataFrame(results).to_csv(out/"metrics.csv", index=False)
    print(pd.DataFrame(results).round(3).to_string(index=False))


def export_private():
    """Write only verified JPEG bytes under generated safe names, never archive paths."""
    out = BASE/"ovarian-review"
    out.mkdir(exist_ok=False)
    rows = []
    for i, (category, data) in enumerate(source(), 1):
        if not data.startswith(b"\xff\xd8") or cv2.imdecode(np.frombuffer(data, np.uint8), 0) is None:
            raise ValueError("Expected a readable JPEG")
        folder = out/category
        folder.mkdir(exist_ok=True)
        file = folder/f"frame-{i:03d}.jpg"
        with file.open("xb") as stream:
            stream.write(data)
        rows.append(dict(file=file.relative_to(out).as_posix(), label=category, sha256=sha(data)))
    pd.DataFrame(rows).to_csv(out/"manifest.csv", index=False)
    (out/"SOURCE.txt").write_text(
        "Borna et al. (2025), DOI 10.3389/fphys.2025.1520898. CC BY 4.0.\n"
        "https://github.com/HananSaadat/ovarian_ultrasound_dataset\n"
        "https://creativecommons.org/licenses/by/4.0/\n"
        "Renamed JPEGs, original bytes. Check for identifiers before use. Local review only.\n")
    print(pd.DataFrame(rows).groupby("label").sha256.agg(["size", "nunique"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-private", action="store_true")
    if parser.parse_args().export_private:
        export_private()
    else:
        run()
