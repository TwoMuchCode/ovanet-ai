"""Compare the incremental website guard against the frozen Phase 4.5 gate."""
from concurrent.futures import ThreadPoolExecutor
import cv2
import pandas as pd
from .prepare import HOME, ROOT, PACK, verify, sha
from .controls import controls, fresh_controls
from ovanet.uploads import reject_flat_graphics, decode, UploadError


def incremental(entry):
    key,path,expected,accepted = entry
    if not accepted:
        return key,False
    content = path if isinstance(path,bytes) else path.read_bytes()
    if sha(content)!=expected:
        raise ValueError("Image changed")
    try:
        reject_flat_graphics(decode(content))
        return key,True
    except UploadError:
        return key,False


def run():
    cv2.setNumThreads(1)
    s = pd.read_csv(HOME/"screen-v2.csv")
    # Source plus key is required because fixtures can share a number.
    lookup = s.set_index(["source","key"]).legacy
    entries = []
    for category,name,content in [*controls(),*fresh_controls()]:
        k=(category,name)
        entries.append((k,content,sha(content),lookup[k]))
    for r in verify().itertuples():
        k=("cohort",r.key)
        entries.append((k,PACK/(r.key+".jpg"),r.sha256,lookup[k]))
    base = ROOT/".local/validation_collection"
    for name in ("local","Original","XAI","Hospital"):
        df = pd.read_csv(base/"08_Research_Results"/(name+".csv"))
        for r in df.drop_duplicates("sha256").itertuples():
            if pd.notna(r.file) and r.file.endswith((".jpg",".png")):
                k = (r.source,r.id)
                entries.append((k,base/r.file,r.sha256,lookup[k]))
    with ThreadPoolExecutor(4) as pool:
        scores = dict(pool.map(incremental,entries))
    assert len(scores)==len(s)
    s["website"] = [scores[(r.source,r.key)] for r in s.itertuples()]
    s.to_csv(HOME/"website.csv",mode="x",index=False)
    print(s.groupby("source")[["legacy","candidate","website"]].sum())


if __name__=="__main__":
    run()
