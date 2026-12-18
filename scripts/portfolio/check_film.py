"""Decode the full film, check the voice windows and inspect the timed captions."""
import hashlib
import sys
import subprocess
import cv2
import numpy as np
from .film_voice import WORK, ROOT
from .film_sound import FPS, timeline, RATE

sys.path.insert(0, str(ROOT / ".venv/browser-test"))
from imageio_ffmpeg import get_ffmpeg_exe

(WORK / "previews").mkdir(parents=True, exist_ok=True)
movie = ROOT / ".local/portfolio/Behind-the-Score.mp4"
scenes = list(timeline())
expected = sum(row[2] for row in scenes)
capture = cv2.VideoCapture(str(movie))
assert capture.get(cv2.CAP_PROP_FPS) == FPS
checks = {start+round(length*.66):key for key,start,length,*_ in scenes}
frames = 0
while True:
    ok, picture = capture.read()
    if not ok:
        break
    if frames in checks:
        assert picture.shape == (720,1280,3)
        cv2.imwrite(str(WORK / "previews" / ("review-"+checks[frames]+".jpg")),picture)
    frames += 1
capture.release()
assert frames == expected
args = [get_ffmpeg_exe(),"-v","error","-xerror","-i",str(movie)]
audio = np.frombuffer(subprocess.check_output(args+["-map","0:a","-ac","1","-ar","24000","-f","f32le","-"]), "<f4")
assert abs(len(audio)/RATE - frames/FPS) < .08
for key,start,length,lead,voice,text in scenes:
    a = round(start*RATE/FPS) + lead
    correlation = np.corrcoef(voice, audio[a:a+len(voice)])[0,1]
    assert correlation > .65, (key,correlation)
subs = subprocess.check_output(args+["-map","0:s","-f","webvtt","-"]).decode()
assert subs.count("-->") == (WORK/"film.vtt").read_text().count("-->")
print(frames, "frames,", len(scenes), "voice windows,", subs.count("-->"), "captions")
print(hashlib.sha256(movie.read_bytes()).hexdigest())
