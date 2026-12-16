"""Load trusted local research checkpoints only. Never invoked by the application."""
import json
import time
import joblib
import cv2
import numpy as np
import pandas as pd
import torch
from .features import VERSION, KINDS, prepare, classical, tensor, backbone
from .train import FROZEN, MODELS, score
from .prepare import HOME, PACK
from .guard import checked


class Predictor:
    def __init__(self, directory, name, fold, weights=HOME/"pretrained"):
        if name not in MODELS or fold not in range(4):
            raise ValueError("Unknown model or fold")
        prefix = directory / f"{name}-{fold}"
        cfg = json.loads(prefix.with_suffix(".json").read_text())
        if (cfg["model"],cfg["fold"],cfg["version"],cfg["manifest"]) != (name,fold,VERSION,FROZEN):
            raise ValueError("Checkpoint metadata mismatch")
        self.cfg, self.name = cfg,name
        self.net = None
        self.size = prefix.with_suffix(".json").stat().st_size
        if name in KINDS:
            self.net = backbone(name,weights)
            self.model = torch.nn.Linear(512 if name=="resnet18" else 1280,1)
            path = prefix.with_suffix(".pt")
            self.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            self.model.eval()
            self.size += path.stat().st_size + sum(t.numel()*t.element_size() for t in self.net.state_dict().values())
        elif name!="majority":
            path = prefix.with_suffix(".joblib")
            self.model = joblib.load(path)
            self.size += path.stat().st_size
        else:
            self.model = None

    def predict(self,content):
        gray = checked(content)
        value = self.image_score(gray)
        distance = value-self.cfg["cut"]
        label = ("Inconclusive" if abs(distance)<self.cfg["radius"] else
                 "Visible" if distance>=0 else "Not-visible")
        return value,label

    def image_score(self,gray):
        if self.net is not None:
            with torch.no_grad():
                x = self.net(tensor([prepare(gray)])).numpy()
        else:
            features = classical(gray)
            x = np.array([features.get(self.name,features["standard"])])
        return float(score(self.model,x,self.cfg)[0][0])

    def gradcam(self,gray):
        if self.net is None:
            raise ValueError("Grad-CAM needs a trained CNN head")
        im = prepare(gray)
        x = tensor([im]).requires_grad_()
        saved = []
        block = self.net.layer4 if self.name=="resnet18" else self.net.features[-1]
        handle = block.register_forward_hook(lambda mod,inputs,output:saved.append(output))
        try:
            z = self.model(self.net(x)).sum()
            gradient = torch.autograd.grad(z,saved[0])[0]
            cam = (saved[0]*gradient.mean((2,3),keepdim=True)).sum(1,keepdim=True).relu()
            cam = torch.nn.functional.interpolate(cam,(224,224),mode="bilinear",align_corners=False)
            heat = cam.detach().squeeze().numpy()
            return im,heat/max(1e-12,heat.max())
        finally:
            handle.remove()


def inspect(directory=HOME/"development-v2",folder=PACK,weights=HOME/"pretrained",gate=True):
    import matplotlib.pyplot as plt
    if gate:
        from ovanet.uploads import UploadError
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows = pd.read_csv(directory/"predictions.csv")
    speeds,attn = [],[]
    for name,r in rows.groupby("model"):
        chosen = r[r.fold==0].head(21)
        model = Predictor(directory,name,0,weights)
        times = []
        for row in chosen.itertuples():
            content = (folder/(row.key+".jpg")).read_bytes()
            start = time.perf_counter()
            if gate:
                try:
                    p,_ = model.predict(content)
                except UploadError:
                    continue
            else:
                p = model.image_score(cv2.imdecode(np.frombuffer(content,np.uint8),0))
            times.append(1000*(time.perf_counter()-start))
            if not np.isclose(p,row.score,atol=1e-5):
                raise ValueError("Saved inference does not match training")
        speeds.append((name,model.size,len(times)-1,np.median(times[1:]),np.percentile(times[1:],95)))
        if name not in KINDS:
            continue
        fig,axes = plt.subplots(3,4,figsize=(10,8),squeeze=False)
        for k,fold in r.groupby("fold"):
            model = Predictor(directory,name,k,weights)
            for j,(actual,decision) in enumerate([(1,1),(1,0),(0,1),(0,0)]):
                ax = axes[k,j]
                ax.axis("off")
                cases = fold[(fold.y==actual)&(fold.decision==decision)]
                if not len(cases):
                    continue
                key = cases.key.iloc[0]
                gray = cv2.imread(str(folder/(key+".jpg")),0)
                im,heat = model.gradcam(gray)
                total = float(heat.sum())
                border = np.ones_like(im,bool)
                border[22:-22,22:-22]=False
                attn.append(dict(model=name,fold=k,key=key,y=actual,decision=decision,
                                 margin=heat[border].sum()/total if total else None,
                                 dark=heat[im==0].sum()/total if total else None))
                ax.imshow(im,cmap="gray")
                ax.imshow(heat,cmap="inferno",alpha=.55*heat,vmin=0,vmax=1)
                ax.set_title(f"{key}   {actual} / {decision}")
        fig.tight_layout()
        fig.savefig(directory/(name+"-gradcam.png"))
        plt.close(fig)
    pd.DataFrame(speeds,columns=["model","bytes","n","median_ms","p95_ms"]).to_csv(directory/"cpu.csv",index=False)
    pd.DataFrame(attn).to_csv(directory/"attention.csv",index=False)


if __name__=="__main__":
    inspect()
