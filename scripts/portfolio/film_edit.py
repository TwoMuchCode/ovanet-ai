"""Cut the OvaNet case study from synthetic screen captures and two credited photographs."""
from functools import lru_cache
import subprocess
import sys


from .film_voice import ROOT, WORK
from .film_sound import timeline, FPS
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(ROOT / ".venv/browser-test"))
from imageio_ffmpeg import get_ffmpeg_exe

W, H = 1280, 720
OUT = ROOT / ".local/portfolio"
cv2.setNumThreads(3)
WHITE, DIM, LIME, TEAL, CORAL = "#f6f6eb", "#aec8c8", "#d9fd85", "#52eadb", "#ff9977"
SANS, BOLD, SERIF, MONO = "segoeui.ttf","segoeuib.ttf","georgiai.ttf","consola.ttf"
Y,X = np.mgrid[0:H,0:W]
glow = np.exp(-((X-980)**2+(Y-320)**2)/250000)
noise = np.random.default_rng(95).normal(0,1.55,glow.shape)
BG = np.uint8(np.clip(np.array([3,15,23])+glow[:,:,None]*[4,40,40]+noise[:,:,None],0,255))
shade = np.uint8(255*np.clip(.17+.78*X/W-.28*(Y/H)**4,0,1))
del X,Y,glow,noise


def ease(t):
    t = max(0,min(1,t))
    return t*t*(3-2*t)


@lru_cache(90)
def font(name,size):
    return ImageFont.truetype(name,size)


@lru_cache(300)
def words(text,size,face,color):
    f = font(face,size)
    a,b,c,d = f.getbbox(text)
    pic = Image.new("RGBA",(c-a+8,d-b+8))
    ImageDraw.Draw(pic).text((4-a,4-b),text,font=f,fill=color)
    return pic


@lru_cache(24)
def asset(name):
    if name == "export":
        return np.array(Image.open(OUT/"previews"/"export.jpg").convert("RGB"))
    pic = ImageOps.exif_transpose(Image.open(WORK/(name+".jpg"))).convert("RGB")
    if name in ("hall","room"):
        pic.thumbnail((2200,2600))
    return np.array(pic)


def crop(pic,w,h,z=1,x=.5,y=.5):
    ph,pw = pic.shape[:2]
    s = max(w/pw,h/ph)*z
    cw,ch = round(w/s),round(h/s)
    a,b = round((pw-cw)*x),round((ph-ch)*y)
    return Image.fromarray(cv2.resize(pic[b:b+ch,a:a+cw],(w,h),interpolation=cv2.INTER_LINEAR))


@lru_cache(1)
def hero():
    cap = cv2.VideoCapture(str(OUT/"OvaNet.mp4"))
    frames = []
    for _ in range(143):
        ok, src = cap.read()
        if not ok:
            raise ValueError("Original hero footage missing")
        frames.append(cv2.cvtColor(src[88:640,610:1250],cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def frame(key,t,p,index):
    im = Image.fromarray(BG)
    draw = ImageDraw.Draw(im)

    def txt(x,y,msg,size=22,face=SANS,col=WHITE,delay=0,center=False):
        fade = ease((t-delay)/.52)
        if not fade:
            return
        label = words(msg,size,face,col)
        if center:
            x -= label.width//2
        if fade < 1:
            label = label.copy()
            label.putalpha(label.getchannel("A").point(lambda v:v*fade))
        im.paste(label,(round(x),round(y+17*(1-fade))),label)

    def title(tag,one,two,sub="",x=66,y=180):
        txt(x,y,tag,21,MONO,TEAL)
        txt(x,y+62,one,60,BOLD,WHITE,.14)
        txt(x,y+138,two,61,SERIF,LIME,.34)
        if sub:
            txt(x,y+255,sub,24,SANS,DIM,.68)

    def line(x,y,w,color=TEAL):
        draw.line((x,y,x+int(w*ease(t)),y),color,width=2)

    def photo(name,z,x,y,bright=False):
        a = crop(asset(name),W,H,z,x,y)
        im.paste(a,(0,0),Image.fromarray(shade) if not bright else None)
        draw.rectangle((0,660,1280,720),"#04151c")
        txt(65,678,"ILLUSTRATIVE PHOTOGRAPH    /    "+("LINDA BARTLETT   +   NCI" if name=="room" else "BEENDY234   /   LAGOS"),16,MONO,DIM)
        txt(995,678,"WIKIMEDIA COMMONS",16,MONO,DIM)

    def panel(name,left,top,w,h,z=1,x=.5,y=.5):
        im.paste(crop(asset(name),w,h,z,x,y),(left,top))
        draw.rectangle((left,top,left+w,top+h),outline="#356169",width=1)

    if key in ("cold","reveal","return"):
        # One marker per Normal entry. Ordered by band for display, never patient order.
        n = 0 if key=="cold" else round(34*ease((t-.3)/2.1))
        txt(70,115,"FATEMIEH HOSPITAL    /    NORMAL SUBSET",22,MONO,TEAL)
        txt(63,186,"41" if key=="cold" else str(n),184,BOLD,WHITE if key=="cold" else CORAL)
        txt(72,420,"scans labelled Normal" if key=="cold" else "of 41 scored HIGH",41,SERIF,WHITE,.2)
        line(75,525,425)
        txt(73,555,"Source labels   /   Borna et al." if key=="cold" else "Fusion V2   /   Experimental score",21,SANS,DIM,.5)
        for i in range(41):
            x,y=710+i%7*76,166+i//7*76
            r=int(20*(ease((t-.025*i)/.33) if key=="cold" else 1))
            if r:
                draw.ellipse((x-r,y-r,x+r,y+r),fill=CORAL if i<n else "#537477")
                if i<n:
                    draw.line((x-8,y,x+8,y),"#402126",3)
    elif key=="question":
        photo("room",1.44-.17*p,.07,.52)
        txt(64,223,"What did it",80,BOLD)
        txt(64,330,"actually learn?",80,SERIF,LIME,.45)
    elif key=="title":
        shot = hero()[min(142,round(57+85*ease(p)))]
        im.paste(crop(shot,720,578,1.02,.5,.54),(560,66),Image.fromarray(np.uint8(255*np.clip(np.minimum(np.arange(720),719-np.arange(720))/75,0,1)[None,:]*np.ones((578,1)))))
        draw.rectangle((0,0,W,66),"#02131b")
        draw.rectangle((0,644,W,H),"#02131b")
        txt(68,184,"A FILM BY TEAM TWOMUCHCODE",21,MONO,TEAL)
        txt(62,245,"OvaNet",106,BOLD)
        txt(70,392,"Behind the score",48,SERIF,LIME,.46)
    elif key=="room":
        photo("room",1.02+.14*p,.5,.33,True)
    elif key=="probe":
        photo("room",1.9+.1*p,.06+.8*p,.47,True)
        draw.rectangle((55,492,635,601),"#041821")
        txt(80,515,"The scan",39,BOLD)
        txt(268,515,"or the scanner?",38,SERIF,LIME,1.3)
    elif key=="thesis":
        im.paste(crop(asset("original"),W,H,1.65-.6*p), (0,0),Image.fromarray(shade))
        title("01   /   THE BUILD","Follow the score","back to the pixels.")
    elif key=="input":
        # Full screen with a gentle camera move into the real upload.
        im.paste(crop(asset("upload"),W,H,1+.14*ease(p),.08,.61))
    elif key=="reject":
        title("INPUT VALIDATION","A gradient","scored HIGH.")
        txt(66,439,"60.15   /   Phase 4.5",30,MONO,CORAL,.52)
        txt(66,505,"Current build   /   Rejected",25,BOLD,LIME,2.75)
        panel("gate",675,85,530,545,1.47,.246,.904)
    elif key in ("region","marks","graph","scoring"):
        a,b,idx,one,two,info = {
            "region":("original","region","01","Estimate","the scan area.","Anatomy is unverified."),
            "marks":("original","candidates","02","Flag possible","follicles.","5 viewer candidates"),
            "graph":("candidates","graph","03","Map nearby","spots.","Distance and connectivity"),
            "scoring":("graph","scoring","04","Check the","older detector.","31 scoring candidates"),
        }[key]
        title("LAYER    /    "+idx,one,two,info,x=52,y=191)
        left,top,w,h = 512,133,730,453
        im.paste(crop(asset(a),w,h),(left,top))
        cut = round(w*ease((p-.11)/.6))
        if cut:
            im.paste(crop(asset(b),w,h).crop((0,0,cut,h)),(left,top))
        if 0<cut<w:
            draw.line((left+cut,top-12,left+cut,top+h+12),TEAL,3)
        draw.rectangle((left,top,left+w,top+h),outline="#367075")
        txt(left,602,"SYNTHETIC FIXTURE     /     LIVE VIEWER CAPTURE",16,MONO,DIM)
    elif key=="features":
        title("FUSION V2   /   13 INPUTS","5 texture","8 spatial","Signed terms for this frame")
        panel("terms",698,65,462,589,1,.5,.35+.65*p)
        txt(68,501,"First four terms",19,MONO,DIM)
        txt(68,550,"Lower",21,MONO,CORAL,.5)
        txt(380,550,"Raise",21,MONO,LIME,.5)
        for j,val in enumerate(np.array([-.3483,-.0612,-2.8769,.6557])/3):
            x = 267+round(172*val*ease((t-j*.18)))
            draw.line((267,554+j*12,x,554+j*12),CORAL if val<0 else LIME,6)
    elif key=="result":
        panel("score",640,62,540,596,1,.5,0)
        title("SYNTHETIC FRAME","42.07 / 100","Moderate.","An experimental score")
        txt(67,507,"Inconclusive",33,BOLD,CORAL,2.9)
    elif key=="report":
        if .205 < p < .655:
            im.paste(crop(asset("pair"),W,H,1.02,.5,.05*p))
        else:
            im.paste(crop(asset("export"),W,H,1.0+.17*max(0,p-.55),.5,.38))
    elif key=="percent":
        txt(640,125,"02   /   THE INTERNAL TEST",24,MONO,TEAL,0,True)
        txt(640,220,"91.2%",185,BOLD,LIME,.63,True)
        txt(640,462,"agreement on decisive results",41,SERIF,WHITE,.82,True)
        txt(640,571,"166 MATCHES    /    182 DECISIVE",21,MONO,DIM,1.4,True)
    elif key in ("dots","decide","unseen"):
        txt(68,95,"KAGGLE    /    INTERNAL TEST",21,MONO,TEAL)
        if key=="dots":
            title("","287 images","One dot each.", "Distinct image files",y=160)
        elif key=="decide":
            txt(66,205,"166",97,BOLD,LIME)
            txt(70,344,"matched labels",37,SERIF)
            txt(68,446,"16 disagreements",32,BOLD,CORAL,1.6)
        else:
            txt(66,196,"105",115,BOLD)
            txt(69,352,"inconclusive",44,SERIF)
            txt(68,474,"63.4% decisive coverage",26,MONO,LIME,1.1)
        for i in range(287):
            x,y=545+i%21*32,143+i//21*32
            col = "#6b9696"
            if key=="decide" and i<182 and t>i*.012:
                col=LIME if i<166 else CORAL
            if key=="unseen":
                col="#20434c" if i<182 else WHITE
            d = round(10*ease((t-i*.008)/.52)) if key=="dots" else 10
            if d:
                draw.ellipse((x-d,y-d,x+d,y+d),fill=col)
        txt(542,613,"GROUPED FOR DISPLAY    /    IMAGE-LEVEL COUNTS",17,MONO,DIM)
    elif key=="shortcut":
        txt(70,91,"THE SHORTCUT TEST   /   HISTORICAL KAGGLE SPLITS",22,MONO,TEAL)
        txt(68,166,"What if we hide the scan?",57,BOLD)
        for j,label in enumerate(["Width","Height","Brightness","Contrast"]):
            left = 71+j*284
            txt(left,319,label,30,SANS,WHITE,1.1+.56*j)
            if t>1.1+.56*j:
                draw.line((left,301,left+228*ease(t-1.1-.56*j),301),TEAL,2)
        txt(67,427,"0.99",96,BOLD,LIME,4.48)
        txt(341,463,"AUROC, approximately",31,SERIF,WHITE,4.5)
        txt(72,580,"Metadata alone ranked the folder labels. A strong warning about bias.",24,SANS,DIM,4.6)
    elif key=="turn":
        photo("hall",1.01+.21*p,.53,.51)
        title("03   /   THE TRANSFER TEST","A different","scanner.")
    elif key=="hospital":
        txt(68,93,"FATEMIEH HOSPITAL    /    SOURCE LABELS",21,MONO,TEAL)
        txt(65,164,"301 scans",78,BOLD)
        xx=72
        for j,(count,label,col) in enumerate([(41,"Normal",CORAL),(116,"PCO",TEAL),(144,"Dominant follicle",LIME)]):
            width=round(count/301*1120)
            if t>.31*j:
                draw.rectangle((xx,331,xx+round((width-5)*ease(t-.31*j)),394),fill=col)
            txt(xx,427,str(count),42,BOLD,col,.38*j)
            txt(xx,502,label,25,SANS,WHITE,.38*j)
            xx+=width
        txt(70,593,"301 entries   /   299 distinct files   /   Borna et al.",21,MONO,DIM,1)
    elif key=="meaning":
        txt(68,109,"DIFFERENT QUESTIONS",22,MONO,TEAL)
        for i,(label,value) in enumerate([("Training folders","Infected  /  Not infected"),("Hospital labels","Normal  /  PCO  /  Dominant follicle")]):
            y=212+i*108
            txt(68,y,label,31,SANS,DIM,i*.84)
            txt(407,y,value,38,SERIF,WHITE,i*.84)
        line(72,425,1119)
        txt(68,485,"No clinical accuracy claim.",58,BOLD,LIME,3.16)
    elif key=="choice":
        im.paste(crop(asset("app"),W,H,1+1.06*ease(p),.99,.64))
    elif key=="future":
        photo("hall",1.35-.28*p,.5,.5)
        txt(69,131,"WHAT COMES NEXT",23,MONO,TEAL)
        for j,label in enumerate(("Expert annotations","Multiple scanners","Unseen patients")):
            txt(65,220+104*j,label,54,BOLD,WHITE if j!=2 else LIME,.7+1.43*j)
    elif key=="end":
        txt(640,132,"OVANET    /    TEAM TWOMUCHCODE",22,MONO,TEAL,0,True)
        txt(640,234,"Follow the evidence.",70,BOLD,WHITE,.24,True)
        txt(640,331,"Question the score.",70,SERIF,LIME,2.1,True)
        txt(640,498,"Research and education only. No clinical diagnosis.",23,SANS,DIM,3.6,True)
        txt(640,581,"REACT    /    FASTAPI    /    OPENCV    /    SCIKIT-LEARN",18,MONO,DIM,4.1,True)
    return im


def run(preview=False):
    (WORK / "previews").mkdir(parents=True, exist_ok=True)
    scenes = list(timeline())
    if not preview:
        proc = subprocess.Popen([get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo",
             "-pix_fmt","rgb24","-s","1280x720","-r",str(FPS),"-i","-","-an","-c:v","libx264",
             "-pix_fmt","yuv420p","-crf","17","-preset","veryfast","-threads","4",str(WORK/"cut.mp4")],
             stdin=subprocess.PIPE)
    prev = None
    for index,(key,_,count,*_) in enumerate(scenes):
        for j in ([round(count*.8)] if preview else range(count)):
            img = frame(key,j/FPS,j/count,index)
            if preview:
                img.save(WORK/"previews"/("still-"+key+".jpg"),quality=94)
                continue
            if j<10 and prev is not None and key not in ("reveal","decide","unseen","percent"):
                img = Image.blend(prev,img,ease((j+1)/10))
            if key=="end" and j>count-30:
                img = Image.blend(img,Image.new("RGB",img.size),ease((j-count+30)/30))
            proc.stdin.write(img.tobytes())
        prev=img
        if not preview:
            print(key,flush=True)
    if not preview:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoder failed")
        mux()


def mux():
    subprocess.run([get_ffmpeg_exe(),"-loglevel","error","-y","-i",str(WORK/"cut.mp4"),
        "-f","f32le","-ar","24000","-ac","2","-i",str(WORK/"mix.raw"),"-i",str(WORK/"film.vtt"),
        "-map","0:v","-map","1:a","-map","2:s","-c:v","copy","-c:a","aac","-b:a","192k",
        "-af","loudnorm=I=-16:TP=-1.7:LRA=9","-ar","48000","-c:s","mov_text","-metadata:s:s:0","language=eng",
        "-metadata","title=OvaNet | Behind the Score","-movflags","+faststart",str(OUT/"Behind-the-Score.mp4")],check=True)


if __name__=="__main__":
    run("--preview" in sys.argv)
