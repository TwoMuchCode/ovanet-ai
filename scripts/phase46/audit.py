"""Diagnostic associations and within-component errors. No refitting."""
import cv2
import pandas as pd
import numpy as np
from .prepare import ROOT, HOME, PACK, verify
from .inference import Predictor
from .features import KINDS


def audit():
    d = verify()
    original = pd.read_csv(ROOT/"data/raw/phase2c/review.csv")
    overlay = pd.read_csv(ROOT/".local/validation_collection/08_Research_Results/overlay.csv")
    d = d.merge(original[["row","width","height","brightness","contrast","dark_border","bright_border","origin"]],
                on="row",validate="one_to_one")
    d["id"] = d.row.map(lambda i:f"PCOSGen_{i:05}")
    # Use hashes for mapping. ZIP member order may differ from Phase 2C row order.
    local = pd.read_csv(ROOT/".local/validation_collection/08_Research_Results/local.csv")
    link = local[local.source=="PCOSGen"].merge(overlay,on="id").drop_duplicates("sha256")
    d = d.drop(columns="id").merge(link[["sha256","aligned_marks"]],on="sha256",validate="one_to_one")
    assert len(d)==396
    for folder in (HOME/"development-v2",HOME/"stress-v1"):
        scores = pd.read_csv(folder/"predictions.csv").merge(d.drop(columns=["y","component","fold"]),on="key")
        cols = ["width","height","brightness","contrast","dark_border","bright_border","aligned_marks"]
        scores.groupby("model").apply(lambda r:r[cols+["score"]].corr("spearman").score[cols],
                                      include_groups=False).to_csv(folder/"acquisition.csv")
        scores.groupby(["model","origin","y"]).decision.agg(["size","mean"]).to_csv(folder/"origin.csv")
        groups = pd.read_csv(folder/"groups.csv").query("unit=='component' and positive>0 and positive<n")
        report = groups.groupby("model").agg(mixed_groups=("id","size"),within_auc=("auc","mean"),
            tn=("TN","sum"),fp=("FP","sum"),fn=("FN","sum"),tp=("TP","sum"))
        report.to_csv(folder/"mixed.csv")
        print(folder.name,report.round(3))


def heat_only():
    """View the spatial distribution of activation without sending images anywhere."""
    import torch
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    folder = HOME/"development-v2"
    cases = pd.read_csv(folder/"attention.csv")
    fig,axes = plt.subplots(4,6,figsize=(11,7))
    for ax in axes.flat:
        ax.axis("off")
    for j,name in enumerate(KINDS):
        col = 0
        for fold,rows in cases[cases.model==name].groupby("fold"):
            model = Predictor(folder,name,int(fold))
            for r in rows.itertuples():
                ax = axes[j*2+col//6,col%6]
                _,cam = model.gradcam(cv2.imread(str(PACK/(r.key+".jpg")),0))
                ax.imshow(cam,cmap="magma",vmin=0,vmax=1)
                ax.set_title(f"{name[:3]} {r.y}/{r.decision}",fontsize=9)
                col+=1
    fig.tight_layout()
    fig.savefig(folder/"heat-only.png")
    plt.close(fig)


if __name__=="__main__":
    audit()
    heat_only()
