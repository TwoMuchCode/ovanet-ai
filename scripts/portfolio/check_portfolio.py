"""Check the portfolio file without launching a server or accessing a database."""
from pathlib import Path
import time
import sys

from scripts.check_web import sync_playwright

folder = Path(__file__).resolve().parents[2] / ".local" / "portfolio"
source = folder.parent / "showcase/index.html" if "--staged" in sys.argv else folder / "OvaNet.html"
url = source.as_uri()
(folder / "previews").mkdir(parents=True, exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="msedge")
    page = browser.new_page(offline=True, has_touch=True)
    page.set_default_timeout(20000)
    requests = []
    page.on("request", lambda r: requests.append(r.url[:100]))
    page.goto(url, timeout=60000)
    def wait_video(prop, condition):
        for _ in range(80):
            if condition(page.locator("video").evaluate("(v, prop) => v[prop]", prop)):
                return
            time.sleep(.1)
        raise AssertionError(prop)

    wait_video("duration", lambda value: value and value > 40)
    if "Behind the Score" in page.title():
        video = page.locator("video")
        video.evaluate("v => v.textTracks[0].mode = 'showing'")
        page.wait_for_timeout(800)
        assert video.evaluate("v => v.textTracks[0].cues.length") == 50
        page.get_by_text("Read the transcript").click()
        assert "Forty-one hospital scans" in page.locator("details").first.inner_text()
        page.get_by_text("Read the transcript").click()
        page.evaluate("scrollTo(0,0)")
    assert not page.locator("script, input, form, iframe").count()
    for w, h in [(1366, 900), (360, 780)]:
        page.set_viewport_size(dict(width=w, height=h))
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=folder / "previews" / f"case{w}.jpg")
        if w == 360 and "Behind the Score" in page.title():
            credits = page.get_by_text("Research notes and credits")
            credits.tap()
            assert page.locator("details").last.evaluate("el => el.open")
            credits.tap()
            page.evaluate("scrollTo(0,0)")
    page.locator("video").evaluate("v => {v.muted = true; return v.play()}")
    wait_video("currentTime", lambda value: value > .4)
    page.locator("video").evaluate("v => v.currentTime = v.duration - 0.5")
    wait_video("ended", bool)
    assert all(r == url or r.startswith("data:") for r in requests), requests
    print("Offline Edge playback, network isolation and both widths passed")
    browser.close()
