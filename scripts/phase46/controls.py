"""Measure both gates on local data. No clinical image transmission."""
from pathlib import Path
import hashlib
import numpy as np
import cv2
import pandas as pd
from skimage import data
from .guard import reason
from .prepare import SEED, PACK, HOME, ROOT, verify
from ovanet.uploads import decode, screen, UploadError


def png(a):
    return cv2.imencode(".png",a)[1].tobytes()


def controls():
    rng = np.random.default_rng(SEED)
    for name in ["astronaut","coffee","camera","coins","rocket","chelsea","text","retina"]:
        im = getattr(data,name)()
        if im.ndim == 3:
            yield "retina" if name=="retina" else "photo", name, png(cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
            im = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        yield "retina" if name=="retina" else "photo", name+"-gray", png(im)
    for n, size in enumerate([160,224,256,384,512]):
        x,y = np.indices((size,size))
        a = np.full((size,size),120,np.uint8)
        for kind,im in [("ramp",x),("diagonal",x+y),("radial",np.hypot(x-size/2,y-size/2))]:
            yield "gradient",kind+str(n),png(np.uint8(im*255./im.max()))
        yield "noise",str(n),png(rng.integers(0,256,a.shape,dtype="uint8"))
        yield "blank",str(n),png(a)
        yield "low_information",str(n),png(a+rng.integers(0,4,a.shape,dtype="uint8"))
        for category,bg in [("screenshot",32),("document",250)]:
            page = np.full_like(a,bg)
            cv2.rectangle(page,(5,7),(size-5,25),140,-1)
            for j in range(42,size,20):
                cv2.putText(page,"Data 0123 : controls",(9,j),0,.48,255-bg,1,cv2.LINE_AA)
            yield category,str(n),png(page)
        yield "blur",str(n),png(cv2.GaussianBlur(cv2.resize(data.camera(),a.shape),(41,41),10))
    yield "corrupted","truncated",png(data.camera())[:40]
    yield "corrupted","invalid",b"not an image"
    yield "corrupted","empty",b""
    for name,expected in [
            ("Normal_adult_kidney.jpg","1b6ee37e2f79a5242336b4f59009bf48db84c38723947a524c4abba7a09c608b"),
            ("Ultrasonography_of_sludge_and_gallstones.jpg","fa7376fbaa22546b7525bedb00bbcdba845988656a8d06e5200613af860949d4")]:
        path = HOME/"controls"/name
        if not path.exists():
            import requests
            h = hashlib.md5(name.encode()).hexdigest()
            response = requests.get(f"https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/{name}",
                headers={"User-Agent":"OvaNet-educational-research/1.0 (local offline validation; two example downloads)"},timeout=35)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() == expected:
                path.write_bytes(response.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Control file changed")
        yield "other_ultrasound",name,path.read_bytes()


def analyze(content):
    try:
        image = decode(content)
        screen(image)
    except UploadError as exc:
        return False,False,str(exc)
    problem = reason(image)
    return True,not problem,problem


def fresh_controls():
    """Additional development challenges for v2. New seeds and chart layouts."""
    rng = np.random.default_rng(4611)
    for i in range(4):
        a = np.clip(rng.normal(125,35,(193+i*63,377)),0,255).astype("uint8")
        yield "fresh_noise",str(i),png(a)
        im = np.full((270,430),60+i*30,np.uint8)
        for x in range(5,405,40):
            cv2.rectangle(im,(x,30+i*5),(x+35,240),int(rng.integers(20,240)),-1)
        cv2.putText(im,"Chart 1",(6,23),0,.6,255,1,cv2.LINE_AA)
        yield "fresh_chart",str(i),png(im)
        # Defocus images of unfamiliar objects.
        yield "fresh_blur",str(i),png(cv2.GaussianBlur(cv2.resize(data.coins(),(300,200)),(31,31),8))


def run():
    cv2.setNumThreads(1)
    out = HOME/"controls"
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for category,name,content in [*controls(),*fresh_controls()]:
        if category!="other_ultrasound":
            path = out/(category+"-"+name+".png")
            if not path.exists():
                path.write_bytes(content)
        rows.append((category,name,*analyze(content)))
    for r in verify().itertuples():
        rows.append(("cohort",r.key,*analyze((PACK/(r.key+".jpg")).read_bytes())))
    base = ROOT/".local/validation_collection"
    # The deployed screen is fixed. Reuse its measured rejections from v1.
    previous = HOME/"screen.csv"
    old = pd.read_csv(previous).set_index("key") if previous.exists() else None
    for name in ("local","Original","XAI","Hospital"):
        inventory = pd.read_csv(base/"08_Research_Results"/(name+".csv"))
        for r in inventory.drop_duplicates("sha256").itertuples():
            if pd.isna(r.file) or not r.file.endswith((".jpg",".png")):
                continue
            content = (base/r.file).read_bytes()
            if hashlib.sha256(content).hexdigest() != r.sha256:
                raise ValueError("Regression input changed")
            if old is None:
                rows.append((r.source,r.id,*analyze(content)))
            elif old.loc[r.id,"legacy"]:
                problem = reason(cv2.imdecode(np.frombuffer(content,np.uint8),cv2.IMREAD_COLOR))
                rows.append((r.source,r.id,True,not problem,problem))
            else:
                rows.append((r.source,r.id,False,False,old.loc[r.id,"reason"]))
    df = pd.DataFrame(rows,columns=["source","key","legacy","candidate","reason"])
    df.to_csv(HOME/"screen-v2.csv",index=False,mode="x")
    print(df.groupby("source").agg(rows=("key","size"),old_pass=("legacy","sum"),new_pass=("candidate","sum")))


if __name__ == "__main__":
    run()
