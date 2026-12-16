"""Grouped development and sealed stress evaluation, using frozen feature extractors."""
import copy
import json
import platform
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from .features import VERSION, VARIANTS, KINDS
from .prepare import assign, splits, SEED, HOME, PACK, verify

MODELS = ("majority","metadata","border","raw","standard","clahe","svm","forest",*KINDS)
FROZEN = "607526277b7d61b2b4f056b981eed50b5da1a9c964a98b7477cb6dfed5eff599"


def weights(y,g):
    # Equal class mass, equal components inside each class.
    pairs = g*2+y
    w = np.zeros(len(y))
    for c in (0,1):
        idx = y==c
        ids, rev, sizes = np.unique(pairs[idx],return_inverse=True,return_counts=True)
        if not len(ids):
            raise ValueError("Missing training class")
        w[idx] = len(y)/2/len(ids)/sizes[rev]
    return w


def equal_groups(g):
    _,idx,n = np.unique(g,return_counts=True,return_inverse=True)
    w = 1/n[idx]
    return w/w.mean()


def head_fit(x,y,w,seed,device,epochs=60,val=None):
    torch.manual_seed(int(seed))
    head = nn.Linear(x.shape[1],1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    loss = nn.BCEWithLogitsLoss(reduction="none")
    def batch(a,b,c):
        return [torch.as_tensor(q,dtype=torch.float32,device=device) for q in (a,b,c)]
    features, labels, mass = batch(x,y,w)
    if val is not None:
        vx, vy, vw = batch(*val)
    curve = []
    best = np.inf
    for epoch in range(1,epochs+1):
        head.train()
        for ix in torch.randperm(len(y),device=device).split(32):
            optimizer.zero_grad()
            value = (loss(head(features[ix]).flatten(),labels[ix])*mass[ix]).mean()
            value.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            train_loss = (loss(head(features).flatten(),labels)*mass).mean().item()
            valid = (loss(head(vx).flatten(),vy)*vw).mean().item() if val is not None else None
            curve.append((epoch,train_loss,valid))
            if val is None or valid < best-1e-5:
                best, chosen, state = valid,epoch,copy.deepcopy(head.state_dict())
            if val is not None and epoch-chosen >= 7:
                break
    head.load_state_dict(state)
    return head.cpu().eval(),chosen,curve


def fit(name,x,flip,y,g,tr,va,seed,device,epochs=60):
    w = weights(y[tr],g[tr])
    if name=="majority":
        return None,0,[]
    if name in KINDS:
        # Only indices of training rows contribute augmented views.
        xa = np.concatenate([x[tr],flip[tr]])
        val = None if va is None else (x[va],y[va],weights(y[va],g[va]))
        return head_fit(xa,np.tile(y[tr],2),np.tile(w,2),seed,device,epochs,val)
    # Center exactly constant training columns before weighted variance calculation.
    # Restore the mean so inference still transforms original feature values.
    values = x[tr].copy()
    constant = np.ptp(values, axis=0) == 0
    values[:,constant] = 0
    scale = StandardScaler().fit(values,sample_weight=w)
    scale.mean_[constant] = x[tr[0],constant]
    if name=="forest":
        model = RandomForestClassifier(n_estimators=120,min_samples_leaf=3,random_state=seed)
    elif name=="svm":
        model = SVC(C=1,kernel="rbf")
    else:
        model = LogisticRegression(C=.2,max_iter=1000,random_state=seed)
    model.fit(scale.transform(x[tr]),y[tr],sample_weight=w)
    return (scale,model),0,[]


def margin(model,x):
    if model is None:
        return np.full(len(x),-20.)
    if isinstance(model,nn.Module):
        with torch.no_grad():
            return model(torch.as_tensor(x,dtype=torch.float32)).flatten().numpy()
    scale,clf = model
    a = scale.transform(x)
    if hasattr(clf,"decision_function"):
        return clf.decision_function(a)
    return logit(np.clip(clf.predict_proba(a)[:,1],.001,.999))


def calibrate(z,y,g):
    mass = equal_groups(g)
    clf = LogisticRegression(C=1,max_iter=500).fit(z[:,None],y,sample_weight=mass)
    slope,offset = float(clf.coef_[0,0]),float(clf.intercept_[0])
    if slope <= 0:
        slope,offset = 1.,0.
    p = expit(z*slope+offset)
    cuts = np.unique(np.r_[p,.5])
    pos, neg = mass*y,mass*(1-y)
    gain = (p[None,:]>=cuts[:,None]) @ (pos/pos.sum()-neg/neg.sum())
    i = min(range(len(cuts)),key=lambda j:(-round(gain[j],10),abs(cuts[j]-.5)))
    threshold = float(cuts[i])
    return dict(slope=slope,offset=offset,cut=threshold,
                radius=float(np.quantile(np.abs(p-threshold),.10)))


def score(model,x,cfg):
    z = margin(model,x)
    return expit(z*cfg["slope"]+cfg["offset"]),expit(z)


def save(out,name,fold,model,params):
    prefix = out/f"{name}-{fold}"
    if name in KINDS:
        torch.save(model.state_dict(),prefix.with_suffix(".pt"))
    elif model is not None:
        joblib.dump(model,prefix.with_suffix(".joblib"))
    prefix.with_suffix(".json").write_text(json.dumps(params,indent=2))


def run(folder=PACK,cache=HOME/"features-v1",out=HOME/"development-v2",stress=False,
        device="cpu",names=MODELS,images=True):
    import sklearn,torchvision
    d = verify(folder,images=images)
    if (folder/"manifest.sha256").read_text()!=FROZEN or (cache/"manifest.sha256").read_text()!=FROZEN:
        raise ValueError("Manifest mismatch")
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    (out/"environment.json").write_text(json.dumps(dict(seed=SEED,device=device,python=platform.python_version(),
        torch=torch.__version__,vision=torchvision.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
        prep=VERSION,manifest=FROZEN),indent=2))
    y,g = d.y.to_numpy(),d.component.to_numpy()
    base = np.load(cache/"classical.npz")
    rows,curves,changes,inner_splits = [],[],[],[]
    with threadpool_limits(limits=1):
        for fold,tr,te in splits(d):
            if (fold==3) != stress:
                continue
            inner = assign(d.iloc[tr])
            inner_splits.extend((fold,d.key[i],int(k)) for i,k in zip(tr,inner))
            for name in names:
                flip = None
                if name in KINDS:
                    with np.load(cache/(name+".npz")) as f:
                        x,flip = f["x"],f["flipped"]
                else:
                    x = base[name if name in base else "standard"]
                epoch_list = []
                cfg = dict(slope=1.,offset=0.,cut=.5,radius=0.)
                if name!="majority":
                    oof = np.full(len(d),np.nan)
                    for j in range(3):
                        train,valid = tr[inner!=j],tr[inner==j]
                        assert not set(g[train]) & set(g[valid])
                        m,epoch,curve = fit(name,x,flip,y,g,train,valid,SEED+fold*10+j,device)
                        oof[valid] = margin(m,x[valid])
                        epoch_list.append(epoch)
                        curves.extend((name,fold,j,*v) for v in curve)
                    cfg = calibrate(oof[tr],y[tr],g[tr])
                epochs = int(np.median(epoch_list)) if name in KINDS else 0
                model,_,curve = fit(name,x,flip,y,g,tr,None,SEED+fold*10+3,device,epochs)
                curves.extend((name,fold,-1,*v) for v in curve)
                save(out,name,fold,model,dict(**cfg,model=name,version=VERSION,fold=fold,
                                                manifest=FROZEN,epochs=epochs))
                p,raw = score(model,x[te],cfg)
                for i,v,u in zip(te,p,raw):
                    rows.append(dict(key=d.key[i],component=int(g[i]),fold=fold,y=int(y[i]),model=name,
                                     raw=float(u),score=float(v),decision=int(v>=cfg["cut"]),
                                     uncertain=bool(abs(v-cfg["cut"])<cfg["radius"]),**cfg))
                for j,variant in enumerate(VARIANTS):
                    sample = base["sample"]
                    idx = np.flatnonzero(np.isin(sample,te))
                    if len(idx):
                        a,_ = score(model,x[sample[idx]],cfg)
                        b,_ = score(model,x[len(d)+j*len(sample)+idx],cfg)
                        changes.extend((name,variant,d.key[i],float(abs(v-u)),bool((v>=cfg["cut"])!=(u>=cfg["cut"])))
                                       for i,v,u in zip(sample[idx],a,b))
            print("Completed fold",fold,flush=True)
    pd.DataFrame(rows).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(curves,columns=["model","fold","inner","epoch","train","validation"]).to_csv(out/"learning.csv",index=False)
    pd.DataFrame(inner_splits,columns=["fold","key","inner"]).to_csv(out/"inner.csv",index=False)
    if changes:
        pd.DataFrame(changes,columns=["model","variant","key","delta","flip"]).to_csv(out/"changes.csv",index=False)


if __name__=="__main__":
    import sys
    if "--stress" in sys.argv:
        run(out=HOME/"stress-v1",stress=True)
    else:
        run()
