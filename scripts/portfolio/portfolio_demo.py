"""Produce a captioned portfolio video from the built UI and synthetic fixtures."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.check_web import main, scan, sync_playwright, expect
from imageio_ffmpeg import get_ffmpeg_exe

OUT = ROOT / ".local" / "portfolio"
FPS = 15


def record(url):
    (OUT / "previews").mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("segoeui.ttf", 25)
    bold = ImageFont.truetype("segoeuib.ttf", 19)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url) else r.abort())
        epoch = datetime.now(timezone.utc)
        page.clock.install(time=epoch)
        page.clock.pause_at(epoch + timedelta(seconds=2))
        page.goto(url)
        page.evaluate("document.fonts.ready")
        page.clock.run_for(150)
        encoder = subprocess.Popen([
            get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", "1280x800", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "OvaNet.mp4")
        ], stdin=subprocess.PIPE)
        previous = None

        def scene(title, caption, count, still=None):
            nonlocal previous
            shot = Image.open(BytesIO(page.screenshot(type="jpeg", quality=95)))
            if still:
                shot.save(OUT / "previews" / (still + ".jpg"), quality=92)
            frame = Image.new("RGB", (1280, 800), "#01151d")
            frame.paste(shot)
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 720, 1280, 721), "#22636b")
            draw.text((36, 758), title, font=bold, fill="#4de8dc", anchor="lm")
            draw.text((244, 758), caption, font=font, fill="#f3fffd", anchor="lm")
            draw.text((1244, 758), "SYNTHETIC DEMO", font=bold, fill="#d4ff78", anchor="rm")
            assert draw.textlength(caption, font) < 820
            if count > 1 and previous:
                for i in range(1, 6):
                    encoder.stdin.write(Image.blend(previous, frame, i / 6).tobytes())
            raw = frame.tobytes()
            for _ in range(count):
                encoder.stdin.write(raw)
            previous = frame

        def click(name):
            page.get_by_role("button", name=name, exact=True).click()

        try:
            for i in range(143):
                page.clock.run_for(100)
                scene("01   /   OVANET", "Explore an ultrasound frame through three visual layers.", 1,
                      "overview" if i == 138 else None)
            page.clock.resume()
            page.get_by_role("link", name="Analyze", exact=True).click()
            page.locator('input[type="file"]').first.set_input_files(scan(1))
            expect(page.get_by_alt_text("Selected scan preview")).to_be_visible()
            scene("02   /   INPUT", "Check a synthetic frame before running local analysis.", 48, "input")
            click("Analyze scan")
            expect(page.get_by_text("Scan review", exact=True)).to_be_visible(timeout=20000)
            for layer, caption in [
                ("Region", "Estimate the scan area. Anatomy is unverified."),
                ("Candidates", "Inspect possible follicles alongside the original image."),
                ("Graph", "Connect nearby candidates to explore spatial patterns."),
                ("Scoring", "See the separate detector used by the original model."),
            ]:
                click(layer)
                page.wait_for_timeout(350)
                scene("03   /   REVIEW", caption, 48, layer.lower())
            click("Save or export")
            scene("04   /   PRIVACY", "Choose what to save. Live PDF reports include images.", 60, "export")
            with page.expect_download() as download:
                click("Download PDF")
            assert Path(download.value.path()).read_bytes().startswith(b"%PDF")
            page.get_by_role("link", name="Research Lab", exact=True).click()
            expect(page.get_by_text("Behind the numbers.")).to_be_visible()
            scene("05   /   EVIDENCE", "105 of 287 internal test images received a moderate score.", 67, "lab")
            click("182 decisive")
            scene("06   /   LIMITS", "91.2% agreement excludes all 105 moderate results.", 67)
            scene("07   /   TRANSFER", "34 of 41 hospital scans labelled Normal scored HIGH.", 75)
        finally:
            encoder.stdin.close()
            code = encoder.wait()
            browser.close()
            if code:
                raise RuntimeError("Video encoding failed")
        print(OUT / "OvaNet.mp4")


if __name__ == "__main__":
    main(record)
