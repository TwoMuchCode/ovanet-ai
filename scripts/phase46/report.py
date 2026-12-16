"""Group bootstrap of fixed predictions and performance plots."""
import numpy as np
import pandas as pd
from .prepare import HOME, SEED


def ratio(a,b):
    a,b = np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)


def metrics(r,w):
    """Rows of w are independent weighting schemes or group bootstrap draws."""
    y,p,d = r.y.to_numpy(),r.score.to_numpy(),r.decision.to_numpy()
    w = np.atleast_2d(w)
    tp,fp,tn,fn = (w @ v for v in (y*d,(1-y)*d,(1-y)*(1-d),y*(1-d)))
    rec,spec = ratio(tp,tp+fn),ratio(tn,tn+fp)
    n = w.sum(1)
    # At equal scores take one threshold for AP and half credit for AUC ties.
    idx = np.argsort(-p)
    end = np.flatnonzero(np.r_[p[idx][1:]!=p[idx][:-1],True])
    pos = (w*y)[:,idx].cumsum(1)[:,end]
    neg = (w*(1-y))[:,idx].cumsum(1)[:,end]
    step = np.diff(pos,axis=1,prepend=0)
    prior = np.column_stack([np.zeros(len(w)),neg[:,:-1]])
    auc = 1-ratio((step*(neg+prior)*.5).sum(1),(tp+fn)*(tn+fp))
    ap = ratio((step*np.nan_to_num(ratio(pos,pos+neg))).sum(1),tp+fn)
    return pd.DataFrame(dict(TN=tn,FP=fp,FN=fn,TP=tp,accuracy=ratio(tp+tn,n),
        balanced=(rec+spec)/2,precision=ratio(tp,tp+fp),recall=rec,specificity=spec,
        f1=ratio(2*tp,2*tp+fp+fn),auc=auc,average_precision=ap,
        brier=ratio(w @ ((p-y)**2),n),uncalibrated_brier=ratio(w @ ((r.raw.values-y)**2),n)))


def summarize(r):
    g,idx,sizes = np.unique(r.component,return_inverse=True,return_counts=True)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(g),np.full(len(g),1/len(g)),size=500)[:,idx]
    df = metrics(r,np.vstack([np.ones(len(r)),1/sizes[idx],draws]))
    ci = df.iloc[2:].quantile([.025,.975]).T
    ci.columns = ["low","high"]
    ci["valid"] = df.iloc[2:].count()
    return df.iloc[0].to_dict(),df.iloc[1].to_dict(),ci


def report(out,screen=None):
    from sklearn.metrics import roc_curve,precision_recall_curve
    import matplotlib.pyplot as plt
    data = pd.read_csv(out/"predictions.csv")
    if screen is not None:
        flags = pd.read_csv(screen).query("source=='cohort'").set_index("key").candidate
        data["passed"] = flags.loc[data.key].to_numpy()
    else:
        data["passed"] = True
    tables,intervals,subgroups,cal = [],[],[],[]
    for name,r in data.groupby("model"):
        eligible = r.passed & ~r.uncertain
        scopes = {"all":r,"selective":r[~r.uncertain],"screened":r[eligible]}
        if r.fold.nunique()>1:
            scopes.update(without_dominant=r[~r.component.isin([1,139])],
                          without_prior_pair=r[~r.component.isin([4,139])])
        for label,a in scopes.items():
            if not len(a):
                continue
            m,eq,ci = summarize(a)
            for kind,values in [("image",m),("equal_group",eq)]:
                tables.append(dict(model=name,scope=label,weight=kind,n=len(a),groups=a.component.nunique(),
                    coverage=len(a)/len(r),rejection=1-r.passed.mean(),
                    indeterminate=(r.passed&r.uncertain).mean(),**values))
            intervals.append(ci.rename_axis("metric").reset_index().assign(model=name,scope=label))
        for key in ["component","fold"]:
            for k,a in r.groupby(key):
                subgroups.append(dict(model=name,unit=key,id=k,n=len(a),positive=a.y.sum(),
                    flagged=a.uncertain.sum(),**metrics(a,np.ones(len(a))).iloc[0].to_dict()))
        for bin_id,a in r.groupby(pd.cut(r.score,np.linspace(0,1,11),include_lowest=True),observed=True):
            cal.append(dict(model=name,bin=str(bin_id),n=len(a),estimate=a.score.mean(),observed=a.y.mean()))
    table = pd.DataFrame(tables)
    table.to_csv(out/"metrics.csv",index=False)
    pd.concat(intervals).to_csv(out/"intervals.csv",index=False)
    pd.DataFrame(subgroups).to_csv(out/"groups.csv",index=False)
    bins = pd.DataFrame(cal)
    bins.to_csv(out/"calibration.csv",index=False)
    if (out/"changes.csv").exists():
        ch = pd.read_csv(out/"changes.csv")
        ch.groupby(["model","variant"])[["delta","flip"]].mean().to_csv(out/"stability.csv")
    fig,axes = plt.subplots(1,3,figsize=(16,5))
    for name,r in data.groupby("model"):
        fpr,tpr,_ = roc_curve(r.y,r.score)
        pr,rec,_ = precision_recall_curve(r.y,r.score)
        axes[0].plot(fpr,tpr,label=name)
        axes[1].plot(rec,pr)
        a = bins[bins.model==name]
        axes[2].plot(a.estimate,a.observed,marker=".")
        if name in ("resnet18","efficientnet_b0"):
            fig2,ax = plt.subplots(1,2,figsize=(10,4))
            cm = metrics(r,np.ones(len(r))).iloc[0][["TN","FP","FN","TP"]].values.reshape(2,2)
            ax[0].imshow(cm,cmap="Blues")
            for (i,j),v in np.ndenumerate(cm):
                ax[0].text(j,i,int(v),ha="center",color="white" if v>cm.max()/2 else "black")
            ax[0].set(xlabel="Predicted",ylabel="Source label",xticks=[0,1],yticks=[0,1])
            curves = pd.read_csv(out/"learning.csv")
            for (k,j),c in curves[(curves.model==name)&(curves.inner>=0)].groupby(["fold","inner"]):
                ax[1].plot(c.epoch,c.train,color="teal",alpha=.55)
                ax[1].plot(c.epoch,c.validation,color="darkorange",alpha=.55)
            ax[1].set(xlabel="Epoch",ylabel="Weighted loss",title="Teal training / orange validation")
            fig2.suptitle(name)
            fig2.tight_layout()
            fig2.savefig(out/(name+"-training.png"))
            plt.close(fig2)
    axes[0].set(xlabel="False positive rate",ylabel="Recall",title="ROC")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Precision and recall")
    axes[2].plot([0,1],[0,1],"k--")
    axes[2].set(xlabel="Score",ylabel="Observed fraction",title="Calibration")
    fig.tight_layout()
    fig.savefig(out/"diagnostics.png")
    plt.close(fig)
    print(table.query("scope=='all' and weight=='image'").round(3).to_string(index=False))
    return table


if __name__=="__main__":
    import sys
    report(HOME/sys.argv[1],HOME/"screen-v2.csv")
