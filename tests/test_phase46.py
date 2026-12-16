"""Synthetic fixtures only. No weight downloads or medical data required."""
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from scripts.phase46 import features, train, report, prepare, guard
from scripts.phase46.inference import Predictor
from ovanet.uploads import UploadError


def image():
    return np.random.default_rng(46).integers(0,255,(154,281),dtype=np.uint8)


def test_letterbox_standardization():
    a = image()
    raw = features.prepare(a,"raw")
    assert raw.shape == (224,224) and raw[:40].max()==0 and raw[110].max()>10
    for k,v in features.classical(a).items():
        np.testing.assert_array_equal(v,features.classical(a)[k])
        assert np.isfinite(v).all()
    assert features.tensor([raw]).shape == (1,3,224,224)
    with pytest.raises(ValueError):
        features.prepare(a,"other")


def test_gate():
    for a in (image(),np.full((256,256),100,np.uint8),
              np.tile(np.arange(256,dtype=np.uint8),(256,1))):
        with pytest.raises(UploadError):
            guard.checked(cv2.imencode(".png",a)[1].tobytes())
    with pytest.raises(UploadError):
        guard.checked(b"not a scan")


def test_group_checks_and_mass():
    d = pd.DataFrame(dict(component=np.repeat(np.arange(12),2),y=[0,1]*12,
                          target=["Not-visible","Visible"]*12,sha256=list(map(str,range(24))),
                          key=[f"scan{i}" for i in range(24)],fold=np.repeat([-1,0,1,2],6)))
    prepare.validate(d)
    for k,tr,te in prepare.splits(d):
        assert not set(d.component[tr]) & set(d.component[te])
    d.loc[0,"fold"]=0
    with pytest.raises(ValueError):
        prepare.validate(d)
    w=train.weights(np.array([1,1,1,0]),np.array([1,1,2,3]))
    assert w[0]+w[1]==w[2] and w[2]*2==w[3]


def test_threshold_and_calibration():
    z = np.array([-.9,.3,.7,-1.,.8,-.5])
    cfg = train.calibrate(z,(z>0).astype(int),np.arange(6))
    assert cfg["slope"]>0 and 0<=cfg["radius"]<=1 and 0<=cfg["cut"]<=1


def test_metrics_with_ties_and_bootstrap():
    frame = pd.DataFrame(dict(y=[1,0,1,0],score=[.1,.1,.7,.4],decision=[0,0,1,0],
                              raw=[.1,.1,.7,.4],component=[2,2,3,4]))
    m,weighted,intervals=report.summarize(frame)
    assert m["auc"]==pytest.approx(roc_auc_score(frame.y,frame.score))
    assert m["average_precision"]==pytest.approx(average_precision_score(frame.y,frame.score))
    assert weighted["accuracy"]==pytest.approx(2.5/3)
    assert intervals.loc["auc","valid"]<=500


def test_checkpoint_roundtrip_and_version(tmp_path):
    a = image()
    x = np.stack([features.classical(a)["standard"]]*6)
    y,g = np.arange(6)%2,np.arange(6)
    model,_,_=train.fit("standard",x,None,y,g,g,None,46,"cpu")
    cfg=dict(model="standard",fold=0,version=features.VERSION,manifest=train.FROZEN,
             cut=.5,radius=.05,slope=1,offset=0)
    train.save(tmp_path,"standard",0,model,cfg)
    predictor=Predictor(tmp_path,"standard",0)
    assert predictor.image_score(a)==pytest.approx(train.score(model,x,cfg)[0][0])
    cfg["version"]="wrong"
    train.save(tmp_path,"standard",0,model,cfg)
    with pytest.raises(ValueError):
        Predictor(tmp_path,"standard",0)


@pytest.mark.parametrize("name",features.KINDS)
def test_cpu_head_and_cam(name,monkeypatch,tmp_path):
    torch.set_num_threads(2)
    net=features.backbone(name)
    monkeypatch.setattr("scripts.phase46.inference.backbone",lambda *args:net)
    a=image()
    x=features.embeddings(net,[features.prepare(a)]*2)
    y=np.arange(2)
    head,epoch,_=train.head_fit(x,y,np.ones(2),46,"cpu",epochs=1)
    cfg=dict(model=name,fold=0,version=features.VERSION,manifest=train.FROZEN,
             slope=1,offset=0,cut=.5,radius=.1)
    train.save(tmp_path,name,0,head,cfg)
    pred=Predictor(tmp_path,name,0)
    assert epoch==1 and pred.image_score(a)==pytest.approx(float(train.score(head,x,cfg)[0][0]),abs=1e-5)
    _,heat=pred.gradcam(a)
    assert heat.shape==(224,224) and np.isfinite(heat).all() and 0<=heat.min()<=heat.max()<=1

def test_private_export_requires_complete_review(tmp_path):
    from scripts.phase46.package import cleared
    review=tmp_path/"review.csv"
    frame=pd.DataFrame(dict(key=["scan0","scan1"],sha256=["a","b"]))
    assert not cleared(frame,review)
    frame.assign(cloud_rights="YES",identifier_review=["CLEAR",""]).to_csv(review,index=False)
    assert not cleared(frame,review)
    frame.assign(cloud_rights="YES",identifier_review="CLEAR").to_csv(review,index=False)
    assert cleared(frame,review)
    assert not cleared(frame.iloc[:1],review)


def test_colab_cells_compile():
    import json
    nb=json.loads((prepare.ROOT/"notebooks/phase46_visibility.ipynb").read_text(encoding="utf8"))
    for cell in nb["cells"]:
        if cell["cell_type"]=="code" and not cell["source"][0].startswith("%"):
            compile("".join(cell["source"]),"colab","exec")
