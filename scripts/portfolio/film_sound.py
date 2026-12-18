"""Compose an original instrumental bed, mix it around the narration and time subtitles."""
from .film_voice import LINES, WORK, clip
import numpy as np
from scipy.signal import butter, sosfilt
import textwrap

FPS = 24
RATE = 24000
STEP = RATE // FPS
BEATS = {"cold": .95, "reveal": 1.25, "question": 1.15, "title": 2.2, "return": 1.05, "end": 3.5}


def timeline():
    start = 0
    for i, (key, text) in enumerate(LINES):
        voice = np.load(clip(key, text))
        lead = .5 if i < 4 else .3
        duration = round((lead + len(voice) / RATE + BEATS.get(key, .58)) * FPS)
        yield key, start, duration, round(lead * RATE), voice, text
        start += duration


def timestamp(x):
    ms = round(x * 1000)
    return f"00:{ms//60000:02}:{ms//1000%60:02}.{ms%1000:03}"


def sound():
    scenes = list(timeline())
    frames = scenes[-1][1] + scenes[-1][2]
    total = frames * STEP
    rng = np.random.default_rng(522)
    narration = np.zeros(total)
    music = np.zeros((total, 2), dtype=np.float32)
    subs = ["WEBVTT\n"]
    locations = {}

    def add(pos, wave, pan=0):
        a = int(pos * RATE)
        b = min(total, a + len(wave))
        if b > a:
            music[a:b] += wave[:b-a, None] * np.array([1-pan, 1+pan])

    def note(pos, midi, gain, decay, pan, pad=False):
        t = np.arange(int(RATE * decay * 3)) / RATE
        angle = 2*np.pi*440*2**((midi-69)/12)*t
        env = np.exp(-t/decay) * (1-np.exp(-t/(.45 if pad else .007)))
        wave = (np.sin(angle)+.36*np.sin(angle*1.002)+.18*np.sin(angle*2.005)+
                .08*np.sin(angle*3.01)*np.exp(-t*6))*env*gain
        add(pos, wave, pan)
        add(pos+.37, wave*.24, -pan)
        add(pos+.74, wave*.11, pan)

    for key, start, length, lead, voice, text in scenes:
        t = start / FPS
        locations[key] = t
        a = start * STEP + lead
        # Smooth breaths between lines while keeping the speaker level consistent.
        gain = min(1.5, .132 / np.std(voice))
        narration[a:a+len(voice)] = np.tanh(voice * gain)
        parts = [text]
        if len(text)>70:
            breaks = [i for i,c in enumerate(text) if c==" " and .3 < i/len(text) < .7]
            cut = min(breaks, key=lambda i: abs(i-len(text)/2) - 17*(text[i-1] in ".?,"))
            parts = [text[:cut], text[cut+1:]]
        count = 0
        for part in parts:
            first = a + len(voice)*count/(len(text)+1)
            count += len(part)+1
            last = a + len(voice)*count/(len(text)+1)
            subs.append(f"{timestamp(first/RATE)} --> {timestamp(last/RATE)}\n{textwrap.fill(part, 39)}\n")
        if key in ("reveal","title","reject","graph","percent","unseen","turn","return","end"):
            if t > 1:
                noise = sosfilt(butter(2, 860, fs=RATE, output="sos"), rng.standard_normal(RATE))
                add(t-.84, noise*np.sin(np.linspace(0,np.pi,RATE))**4 * .041)
            note(t, 38, .10, 1.2, 0)
        if key in ("marks","dots","decide","scoring","return"):
            for j in range(5):
                u = np.arange(2200)/RATE
                add(t+.18+j*.14, np.sin((900+90*j)*u*6.28)*np.exp(-u*83)*.022, j*.18-.4)
    # Slow felt keys and a two-note ostinato. Drop the accompaniment for the reveal.
    chords = [(38,53,57,64),(34,53,57,62),(41,53,60,64),(36,52,55,62)]
    for i,t in enumerate(np.arange(0,total/RATE,3.2)):
        if locations["return"]-.8 < t < locations["meaning"]:
            continue
        root, third, fifth, top = chords[i%4]
        for j,n in enumerate((root, third, fifth, top)):
            note(t+j*.045, n, .048 if not j else .016, 2.15, (j-1.5)*.23, True)
        if t >= locations["title"]:
            note(t+.12,top+12,.023,1.08,.24)
            note(t+1.7,fifth+12,.018,.9,-.32)
        if locations["input"] < t < locations["turn"]:
            for j,n in enumerate((root, fifth, third, top)):
                note(t+j*.8,n+12,.018,.27,(-1)**j*.17)
    release = np.minimum(1, np.arange(total)[::-1]/(RATE*2.7))
    music *= release[:,None]
    (WORK/"film.vtt").write_text("\n".join(subs), encoding="utf8")
    (music+narration[:,None]).astype("<f4").tofile(WORK/"mix.raw")
    print(frames, round(frames/FPS,2), locations)


if __name__ == "__main__":
    sound()
