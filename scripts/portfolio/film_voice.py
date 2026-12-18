"""Render original voice cues privately with the portfolio Kokoro environment."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".local" / "film"
LINES = [
    ("cold", "Forty-one hospital scans carried the same label. Normal."),
    ("reveal", "Our model gave thirty-four of them a high score."),
    ("question", "So what, exactly, had our model learned?"),
    ("title", "This is the story of OvaNet."),
    ("room", "Imagine reviewing an ultrasound. You see a cluster of dark spots. A number appears beside the image."),
    ("probe", "Did the software pick up those spots? Or did it pick up the way the machine took the picture?"),
    ("thesis", "We built a way to follow that number back to the pixels."),
    ("input", "Here's a synthetic frame in the actual app. The first decision is whether to score it at all."),
    ("reject", "A smooth gradient once earned a high score. Now, the app stops it before it reaches the model."),
    ("region", "For a frame that passes, we estimate the scan area. Watch the edges."),
    ("marks", "The viewer marks dark regions that might be follicles. Some of these marks can be wrong."),
    ("graph", "Connect nearby spots, and you can measure how they're spaced. That's the idea behind the graph."),
    ("scoring", "But the trained model uses an older detector. We kept its markers visible in a separate view."),
    ("features", "Five texture measurements and eight spatial features feed the model. You can inspect what pushed the score up or down."),
    ("result", "This frame scored forty-two point zero seven. Moderate. That's an inconclusive result."),
    ("report", "The checklist stays separate. You can compare two assessments, or take the evidence with you in a report."),
    ("percent", "Then came the number that looked great on a slide. Ninety-one point two percent agreement."),
    ("dots", "Here's what that number leaves out. Each dot is one of the two hundred and eighty-seven internal test images."),
    ("decide", "On the decisive results, the model matched a hundred and sixty-six folder labels. It disagreed with sixteen."),
    ("unseen", "And these hundred and five? All inconclusive. More than a third of the test."),
    ("shortcut", "We tried a simpler model. All it got was image size, brightness, and contrast. It could still separate the labels remarkably well."),
    ("turn", "That gave us a reason to worry. What would happen on a different scanner?"),
    ("hospital", "We ran all three hundred and one images from a separate hospital dataset through the app."),
    ("return", "Remember those forty-one scans labelled normal? Thirty-four scored high."),
    ("meaning", "The hospital labels mean something different from the training folders. We couldn't turn that comparison into a diagnostic accuracy claim."),
    ("choice", "So we put the warning right beside the score, where the next person reviewing a scan would see it."),
    ("future", "The next test needs expert annotations, multiple scanners, and patients the model has never seen."),
    ("end", "A score takes a second to read. Knowing when to question it takes a little more work."),
]


def clip(name, text):
    return WORK / "narration" / (name + "-" + hashlib.sha256(text.encode()).hexdigest()[:12] + ".npy")


if __name__ == "__main__":
    from .narrate_demo import Kokoro, VOICE, np
    (WORK / "narration").mkdir(parents=True, exist_ok=True)
    engine = Kokoro(str(VOICE / "kokoro-v1.0.int8.onnx"), str(VOICE / "voices-v1.0.bin"))
    for key, line in LINES:
        path = clip(key, line)
        if not path.exists():
            x, rate = engine.create(line.replace("OvaNet", "Ova Net"), voice="af_heart", speed=.97)
            assert rate == 24000
            active = np.flatnonzero(abs(x) > .005)
            x = x[max(0, active[0]-1200):active[-1]+2100]
            np.save(path, x * (.8 / max(abs(x))))
        print(key, round(len(np.load(path))/24000, 2))
