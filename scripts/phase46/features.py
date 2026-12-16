"""Per-image features shared by fitting, CPU inference and explanations."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

VERSION = "p46-letterbox-v1"
KINDS = ("resnet18","efficientnet_b0")
VARIANTS = ("brightness","contrast","resize","frame")


def change(a, variant):
    if variant == "brightness":
        return cv2.add(a,12)
    if variant == "contrast":
        return np.clip((a.astype(float)-a.mean())*.85+a.mean(),0,255).astype("uint8")
    if variant == "resize":
        return cv2.resize(a,None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA)
    if variant == "frame":
        return np.pad(a,8)
    raise ValueError(variant)


def prepare(a, mode="standard"):
    if a is None or a.ndim != 2 or a.dtype != np.uint8 or mode not in ("raw","standard","clahe"):
        raise ValueError("Expected an 8-bit grayscale image and known preprocessing version")
    if mode != "raw":
        # Estimate a field of view, never an anatomical boundary.
        mask = cv2.morphologyEx((cv2.GaussianBlur(a,(7,7),0)>12).astype("uint8"),
                                cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
        contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if contours and cv2.contourArea(max(contours,key=cv2.contourArea)) > .25*a.size:
            hull = cv2.convexHull(max(contours,key=cv2.contourArea))
            mask = cv2.fillConvexPoly(np.zeros_like(a),hull,1)
            x,y,w,h = cv2.boundingRect(hull)
            a = (a*mask)[y:y+h,x:x+w]
        # Suppress isolated bright annotations at the extreme margins.
        a = a.copy()
        m = max(1, min(a.shape)//40)
        a[:m] = a[-m:] = 0
        a[:,:m] = a[:,-m:] = 0
        valid = a>8
        if valid.any():
            lo,hi = np.percentile(a[valid],(1,99))
            a = np.clip((a.astype(float)-lo)*255/max(hi-lo,1),0,255).astype("uint8")
            if mode == "clahe":
                a = cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8)).apply(a)
            a[~valid] = 0
    h,w = a.shape
    h,w = [max(1,round(x*224/max(h,w))) for x in (h,w)]
    out = np.zeros((224,224),np.uint8)
    y,x = (224-h)//2,(224-w)//2
    out[y:y+h,x:x+w] = cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA)
    return out


def texture(im):
    valid = im > 0
    values = im[valid] if valid.any() else np.array([0])
    hist = np.bincount(values//8,minlength=32)/len(values)
    features = [values.mean(), values.std(), *np.percentile(values,[10,50,90]),
                -np.sum(hist*np.log2(hist+1e-12))]
    lbp = local_binary_pattern(im,8,1,"uniform")
    features.extend(np.bincount(lbp[valid].astype(int),minlength=10)/len(values))
    # Exclude background pairs. Pool directions to reduce orientation dependence.
    glcm = graycomatrix(im//8, [1,4], [0,np.pi/4,np.pi/2,3*np.pi/4],levels=32,symmetric=True)
    for prop in ("contrast","homogeneity","correlation","energy"):
        features.extend(graycoprops(glcm[1:,1:],prop).mean(1))
    return features


def classical(a):
    edge = np.ones_like(a,bool)
    edge[16:-16,16:-16] = False
    b = a[edge]
    return {"metadata":[*a.shape, a.mean(),a.std()],
            "border":[b.mean(),b.std(),(b<15).mean(),(b>220).mean()],
            **{mode:texture(prepare(a,mode)) for mode in ("raw","standard","clahe")}}


def tensor(images):
    import torch
    x = torch.from_numpy(np.stack(images)).float().unsqueeze(1)/255
    return (x - torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


def backbone(name, pretrained=None):
    import torch
    from torchvision import models
    from .prepare import sha
    if name not in KINDS:
        raise ValueError(name)
    res = name=="resnet18"
    weight = models.ResNet18_Weights.DEFAULT if res else models.EfficientNet_B0_Weights.DEFAULT
    net = getattr(models,name)(weights=None)
    if pretrained is not None:
        pretrained.mkdir(parents=True,exist_ok=True)
        path = pretrained / weight.url.split("/")[-1]
        expected = ("f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec" if res else
                    "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934")
        if not path.exists():
            torch.hub.download_url_to_file(weight.url,str(path),hash_prefix=expected)
        if sha(path.read_bytes()) != expected:
            raise ValueError("ImageNet weight mismatch")
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    if res:
        net.fc = torch.nn.Identity()
    else:
        net.classifier = torch.nn.Identity()
    return net.eval().requires_grad_(False)


def embeddings(net,images):
    import torch
    with torch.inference_mode():
        return np.concatenate([net(tensor(images[i:i+16]).to(next(net.parameters()).device)).cpu().numpy()
                               for i in range(0,len(images),16)])


def extract(folder, output, weights, device="cpu"):
    from .prepare import verify
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    d = verify(folder)
    output.mkdir(parents=True,exist_ok=False)
    images = [cv2.imread(str(folder/(r.key+".jpg")),cv2.IMREAD_GRAYSCALE) for r in d.itertuples()]
    # Fixed, never fitted. Reserve rows are never included in fitting or model choice.
    sample = d[d.fold>=0].sort_values("sha256").index[:60].to_numpy()
    items = images + [change(images[i],v) for v in VARIANTS for i in sample]
    values = [classical(a) for a in items]
    std = [prepare(a) for a in items]
    np.savez(output/"classical.npz",sample=sample,**{k:np.array([v[k] for v in values]) for k in values[0]})
    for name in KINDS:
        net = backbone(name,weights).to(device)
        x = embeddings(net,std)
        flipped = embeddings(net,[np.fliplr(a) for a in std[:len(images)]])
        np.savez(output/(name+".npz"),x=x,flipped=flipped)
        print(name,x.shape,flush=True)
    (output/"manifest.sha256").write_bytes((folder/"manifest.sha256").read_bytes())


if __name__ == "__main__":
    from .prepare import HOME, PACK
    extract(PACK, HOME/"features-v1", HOME/"pretrained")
