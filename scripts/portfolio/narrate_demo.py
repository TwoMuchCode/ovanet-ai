"""Narrate the fixed synthetic demo locally with Kokoro."""
from pathlib import Path
import sys
import subprocess
import hashlib

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / ".venv" / d) for d in ("voice-runtime", "voice", "browser-test")]
import numpy as np
from kokoro_onnx import Kokoro
from imageio_ffmpeg import get_ffmpeg_exe

VOICE = ROOT / ".local/voice"
OUT = ROOT / ".local/portfolio"
CUES = [
    (0.35, "What does an A I model actually see in an ultrasound?"),
    (4.55, "With Ova Net, you can follow the evidence, layer by layer."),
    (9.80, "We start with a synthetic scan, processed locally."),
    (13.55, "First, we estimate the scan area."),
    (16.92, "Then we highlight possible follicles."),
    (20.32, "A graph reveals how these spots are arranged."),
    (23.95, "You can also inspect the model's own markers."),
    (27.46, "You choose what to save, or export as a report."),
    (31.82, "How reliable is the score? Look at what gets left out."),
    (36.52, "Over a third of the internal test results were inconclusive."),
    (41.12, "Many normal hospital scans scored high. That's why this is a research tool."),
]


def main():
    movie = OUT / "OvaNet.mp4"
    if hashlib.sha256(movie.read_bytes()).hexdigest() != "78c647ccfe7aa8342c5cdde51637c7c41807bc60e613447b80258509fecbfeb9":
        raise ValueError("Review the edited video and retime cues before narrating.")
    model = Kokoro(str(VOICE / "kokoro-v1.0.int8.onnx"), str(VOICE / "voices-v1.0.bin"))
    rate = 24000
    track = np.zeros(697 * rate // 15, dtype="<f4")
    ff = [get_ffmpeg_exe(), "-loglevel", "error"]
    raw = ["-f", "f32le", "-ar", "24000", "-ac", "1", "-i", "-"]
    for (start, text), end in zip(CUES, [x[0] for x in CUES[1:]] + [46.42]):
        cache = VOICE / (hashlib.sha256(text.encode()).hexdigest() + ".npy")
        if not cache.exists():
            samples, sr = model.create(text, voice="af_heart", speed=1.0)
            assert sr == rate
            np.save(cache, samples)
        samples = np.load(cache)
        active = np.flatnonzero(abs(samples) > .006)
        samples = samples[max(0, active[0]-900):active[-1]+1500]
        samples *= .85 / max(abs(samples))
        speed = max(1, len(samples) / rate / (end-start-.20))
        print(start, round(len(samples)/rate,2), round(speed,2))
        if speed > 1.2:
            raise ValueError("Shorten cue: " + text)
        if speed > 1:
            args = ff + raw + ["-af",f"atempo={speed}","-f","f32le","-"]
            samples = np.frombuffer(subprocess.check_output(args, input=samples.tobytes()), "<f4")
        offset = round(start*rate)
        assert offset+len(samples) < end*rate
        track[offset:offset+len(samples)] = samples
    subprocess.run(ff + ["-y","-i",str(movie)] + raw + [
        "-map","0:v","-map","1:a","-c:v","copy","-af",
        "loudnorm=I=-16:TP=-1.5:LRA=9","-c:a","aac","-ar","48000",
        "-b:a","128k","-movflags","+faststart",str(OUT/"OvaNet-Narrated.mp4")],
        input=track.tobytes(),check=True)


if __name__ == "__main__":
    main()
