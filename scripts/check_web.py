"""Local Edge smoke test. Run after building frontend/dist. No patient data."""
from io import BytesIO
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".venv/browser-test"))
sys.path.insert(0, str(ROOT))
from scripts.synthetic import structured_texture
from playwright.sync_api import expect, sync_playwright


def scan(seed):
    b = BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 256, (320, 450), dtype=np.uint8)
    if seed == 1:
        # Synthetic regression case for the moderate-band layout.
        echo = cv2.imread(str(ROOT / "frontend/public/echo.webp"), 0)
        noise = np.random.default_rng(123).integers(0, 256, echo.shape, dtype=np.uint8)
        pixels = cv2.addWeighted(echo, .7, noise, .3, 0)
    else:
        pixels = structured_texture(pixels)
    Image.fromarray(pixels).save(b, format="PNG")
    return {"name": "fixture.png", "mimeType": "image/png", "buffer": b.getvalue()}


def check(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", args=["--disable-webgl"])
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))

        def button(name):
            return page.get_by_role("button", name=name, exact=True)

        def snap(name):
            path = ROOT / ".local" / "phase5" / (name + ".jpg")
            path.parent.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=path, quality=90)
            with Image.open(path) as img:
                img.thumbnail((900, 700))
                img.save(path, quality=90)

        def fits():
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

        def download(name):
            with page.expect_download() as d:
                button(name).click()
            assert d.value.path().read_bytes().startswith(b"%PDF")

        page.goto(url)
        bundle = page.locator("script[src]").first.get_attribute("src")
        assert "immutable" in page.request.get(url.rstrip("/") + bundle).headers["cache-control"]
        assert page.request.get(url).headers["cache-control"] == "no-store"
        snap("start")
        timing = page.evaluate("""async () => {
          const start = performance.now();
          let count = 0;
          while (performance.now() - start < 2000) {
            await new Promise(requestAnimationFrame);
            count++;
          }
          return [performance.getEntriesByType('navigation')[0].loadEventEnd,
                  count * 1000 / (performance.now() - start)];
        }""")
        print("Local load %.0f ms, animation callbacks %.1f/s" % tuple(timing))
        profile = page.context.new_cdp_session(page)
        def heap():
            profile.send("HeapProfiler.collectGarbage")
            return profile.send("Runtime.getHeapUsage")["usedSize"] / 1048576
        print("Initial JS heap %.1f MiB" % heap())
        fallback = browser.new_page()
        fallback.add_init_script("delete window.ResizeObserver")
        fallback.goto(url)
        expect(fallback.get_by_alt_text("Synthetic ultrasound illustration")).to_be_visible()
        fallback.get_by_role("link", name="Start analysis").first.click()
        expect(fallback.get_by_text("Drop a scan here")).to_be_visible()
        fallback.close()
        expect(button("Pause animation")).to_be_visible()
        page.reload()
        expect(page.locator("output")).to_have_text("Acoustic sweep", timeout=8000)
        page.wait_for_timeout(950)
        snap("sweep")
        expect(page.locator("output")).to_have_text("Candidate detection")
        page.wait_for_timeout(1700)
        snap("spots")
        expect(page.locator("output")).to_have_text("Spatial graph")
        page.wait_for_timeout(1050)
        assert page.evaluate("""() => [...document.querySelectorAll('.marker')].every((ring,i)=>{
           const node=document.querySelectorAll('.node')[i].getBoundingClientRect()
           const rect=ring.getBoundingClientRect()
           return Math.hypot(node.x+node.width/2-rect.x-rect.width/2,
                             node.y+node.height/2-rect.y-rect.height/2)<4
        })"""), "Rings and nodes lost registration"
        snap("graph")
        expect(page.locator("output")).to_have_text("Three layers", timeout=8500)
        button("Pause animation").click()
        snap("planes")
        button("Connections").click()
        explorer = page.locator(".explorer")
        expect(explorer.locator("line").first).to_be_visible()
        explorer.locator("input").fill("55")
        expect(explorer.locator("g")).to_have_attribute("opacity", "0.55")
        snap("explorer")
        button("Scan").click()
        expect(explorer.locator("input")).to_be_disabled()
        page.emulate_media(reduced_motion="reduce")
        page.reload()
        expect(button("Resume animation")).to_be_visible()
        for w, h in [(1920, 1080), (820, 1024), (360, 780)]:
            page.set_viewport_size({"width": w, "height": h})
            fits()
        snap("phone")
        button("Menu").click()
        page.keyboard.press("Escape")
        expect(button("Menu")).to_have_attribute("aria-expanded", "false")
        expect(button("Menu")).to_be_focused()
        button("Menu").click()
        page.get_by_role("link", name="History", exact=True).click()
        expect(page.get_by_text("No saved assessments")).to_be_visible()
        snap("empty")
        button("Menu").click()
        page.get_by_role("link", name="Analyze", exact=True).click()
        fits()
        page.set_viewport_size({"width": 1366, "height": 768})
        snap("upload")
        page.locator(".drop").evaluate("""drop => {
            const dataTransfer = new DataTransfer()
            for (const name of ["a.png","b.png"]) dataTransfer.items.add(new File([], name))
            drop.dispatchEvent(new DragEvent("drop", {dataTransfer, bubbles: true}))
        }""")
        expect(page.get_by_role("alert")).to_contain_text("one scan")
        upload = page.locator('input[type="file"]').first
        upload.set_input_files(scan(3))
        button("Remove").click()
        expect(button("Choose image")).to_be_visible()
        upload.set_input_files(dict(scan(3), name="note.txt", mimeType="text/plain"))
        expect(page.get_by_role("alert")).to_be_visible()
        upload.set_input_files(dict(scan(0), buffer=b"invalid"))
        button("Analyze scan").click()
        expect(page.get_by_role("alert")).to_be_visible()
        snap("rejected")
        for i in (1, 2):
            upload.set_input_files(scan(i))
            start = time.perf_counter()
            button("Analyze scan").click()
            expect(page.get_by_text("Scan review", exact=True)).to_be_visible(timeout=20000)
            expect(page.get_by_text("Fusion V2 returned HIGH", exact=False)).to_be_visible()
            print("Scan %d to review %.2f s" % (i, time.perf_counter() - start))
            for layer in ("Enhanced", "Region", "Candidates", "Original"):
                button(layer).click()
                expect(button(layer)).to_have_attribute("aria-pressed", "true")
            button("Outlines").click()
            expect(page.locator(".trace-help")).to_be_visible()
            if i == 1:
                trace = page.locator(".trace-help select")
                button("Focus").click()
                trace.focus()
                page.keyboard.press("Tab")
                expect(button("Original")).to_be_focused()
                button("Exit").click()
                trace.select_option("0")
                expect(page.locator(".outline-grid polygon").first).to_have_attribute("stroke", "var(--lime)")
                snap("outlines")
            button("Scoring").click()
            expect(page.get_by_text("Legacy Fusion V2 candidates.", exact=False)).to_be_visible()
            button("Graph").click()
            page.get_by_label("Opacity").fill("60")
            page.get_by_label("Before / after").fill("45")
            expect(page.locator(".overlay")).to_have_css("opacity", "0.6")
            expect(page.locator(".overlay")).to_have_css("clip-path", "inset(0px 0px 0px 45%)")
            button("Zoom in").click()
            page.locator(".viewport").press("ArrowRight")
            assert "20px" in page.locator(".plate").get_attribute("style")
            button("Zoom out").click()
            button("Fit").click()
            page.get_by_label("Opacity").fill("100")
            page.get_by_label("Before / after").fill("0")
            page.get_by_text("Explain the score", exact=True).click()
            page.evaluate("window.scrollTo(0,0)")
            snap("moderate" if i == 1 else "viewer")
            button("Save or export").click()
            expect(page.locator(".export h2")).to_be_focused()
            if i == 1:
                expect(page.get_by_text("MODERATE", exact=True)).to_be_visible()
                button("Focus").click()
                for key in ("Tab", "Shift+Tab"):
                    for _ in range(16):
                        page.keyboard.press(key)
                        assert page.evaluate("!!document.activeElement.closest('.viewer.focus')")
                page.keyboard.press("Escape")
                expect(button("Focus")).to_be_focused()
                button("Focus").click()
                button("Exit").click()
                button("Toggle fullscreen").click()
                page.wait_for_function("!!document.fullscreenElement")
                button("Toggle fullscreen").click()
                page.wait_for_function("!document.fullscreenElement")
                page.set_viewport_size({"width": 390, "height": 844})
                fits()
                page.evaluate("scrollTo(0,0)")
                snap("review-phone")
                button("Score").click()
                expect(page.locator(".summary h2").first).to_be_focused()
                expect(page.locator(".summary h2").first).to_be_in_viewport()
                page.set_viewport_size({"width": 1366, "height": 768})
                button("Compare").click()
                expect(page.get_by_text("Compare a second scan", exact=True)).to_be_focused()
                upload.set_input_files(scan(5))
                button("Analyze scan").click()
                expect(page.get_by_text("Compare assessments", exact=True)).to_be_visible(timeout=20000)
                page.get_by_label("Comparison view").select_option("scoring")
                snap("live")
                button("Remove second scan").click()
                page.get_by_text("Compare a second scan", exact=True).click()
            button("Checklist").click()
            expect(page.get_by_text("Clinical checklist", exact=True)).to_be_focused()
            page.get_by_label("Age in completed years").fill("32")
            page.get_by_label("Years since first period").fill("19")
            page.get_by_label("In reproductive years").select_option("true")
            page.get_by_label("Professional ultrasound report").select_option("false")
            page.get_by_label("Age in completed years").fill("16")
            expect(page.get_by_label("Professional ultrasound report")).to_have_count(0)
            page.get_by_label("Age in completed years").fill("32")
            expect(page.get_by_label("Professional ultrasound report")).to_have_value("null")
            page.get_by_label("Professional ultrasound report").select_option("false")
            button("Evaluate checklist").click()
            page.get_by_label("Include reviewed checklist").check()
            page.locator("fieldset").scroll_into_view_if_needed()
            snap("checklist")
            consent = page.get_by_label("I consent")
            expect(consent).not_to_be_checked()
            if i == 2:
                consent.check()
            button("Save assessment").click()
            expect(button("Saved locally")).to_be_visible()
            download("Download PDF")
            if i == 1:
                button("New scan").click()
        page.get_by_role("link", name="Open history").click()
        rows = page.locator(".history-row")
        expect(rows).to_have_count(2)
        snap("saved")
        reference = rows.first.locator("label").inner_text()
        page.get_by_label("Reference", exact=True).fill(reference)
        expect(rows).to_have_count(1)
        page.get_by_label("Reference", exact=True).fill("")
        button("Newest first").click()
        expect(rows.last.locator("label")).to_have_text(reference)
        button("Oldest first").click()
        rows.first.get_by_text("Details").click()
        expect(button("Outlines")).to_have_count(0)
        expect(page.get_by_text("Saved clinical checklist")).to_be_visible()
        button("Back to history").click()
        for i in (0, 1):
            rows.nth(i).get_by_role("checkbox").check()
        page.get_by_placeholder("OVA-", exact=False).fill("missing")
        expect(rows).to_have_count(0)
        expect(page.locator(".chosen")).to_have_count(2)
        button("Reset filters").click()
        expect(rows).to_have_count(2)
        page.set_viewport_size({"width": 360, "height": 780})
        fits()
        page.locator(".selection").scroll_into_view_if_needed()
        snap("history-phone")
        page.set_viewport_size({"width": 1366, "height": 768})
        snap("selection")
        button("Compare (2/2)").click()
        expect(page.get_by_text("Image unavailable")).to_be_visible()
        download("Comparison PDF")
        snap("comparison")
        page.set_viewport_size({"width": 360, "height": 780})
        fits()
        button("Menu").click()
        page.get_by_role("link", name="Research Lab").click()
        for label, section in [("Dataset audit", "sources"), ("Model comparison", "transfer"), ("Coverage", "coverage")]:
            button(label).click()
            expect(page.locator("#" + section)).to_be_focused()
            expect(page.locator("#" + section)).to_be_in_viewport()
            fits()
        button("182 decisive").click()
        expect(page.get_by_text("91.2%", exact=True)).to_be_visible()
        button("Reserved stress split").click()
        page.get_by_label("Chart metric").select_option("auc")
        button("Metadata only 0.935").click()
        fits()
        page.set_viewport_size({"width": 1366, "height": 768})
        page.evaluate("window.scrollTo(0,0)")
        snap("research")
        page.locator(".explore").scroll_into_view_if_needed()
        snap("models")
        print("Final JS heap %.1f MiB" % heap())
        assert not errors, errors
        browser.close()
        print("Edge workflow passed")


def check_private_controls(url):
    """Exercise confirmation dialogs only on a fresh, isolated test server."""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 375, "height": 812}, reduced_motion="reduce")
        page.set_default_timeout(10000)
        page.goto(url + "#history")
        expect(page.get_by_text("No saved assessments")).to_be_visible()
        page.get_by_text("Start analysis", exact=True).first.click()
        upload = page.locator('input[type="file"]').first
        for name, pixels in [
            ("noise", np.random.default_rng(2).integers(0, 256, (320, 450), dtype=np.uint8)),
            ("blank", np.full((256, 256), 100, dtype=np.uint8)),
            ("gradient", np.tile(np.arange(256, dtype=np.uint8), (256, 1))),
        ]:
            upload.set_input_files(dict(scan(2), name=name + ".png",
                                        buffer=cv2.imencode(".png", pixels)[1].tobytes()))
            page.get_by_text("Analyze scan", exact=True).click()
            expect(page.get_by_role("alert")).to_be_visible()
            print(name, page.get_by_role("alert").inner_text())

        for seed in (1, 2):
            upload.set_input_files(scan(seed))
            page.get_by_text("Analyze scan", exact=True).click()
            page.get_by_text("Save assessment", exact=True).click()
            expect(page.get_by_text("Saved locally")).to_be_visible()
            if seed == 1:
                page.get_by_text("New scan", exact=True).click()
        page.get_by_text("Open history", exact=True).click()
        rows = page.locator(".history-row")
        expect(rows).to_have_count(2)
        page.get_by_role("combobox", name="Band").select_option("MODERATE")
        expect(rows).to_have_count(1)
        page.get_by_role("combobox", name="Band").select_option("")
        page.locator('input[type="date"]').first.fill("2100-01-01")
        expect(rows).to_have_count(0)
        page.locator('input[type="date"]').first.fill("")
        expect(rows).to_have_count(2)
        page.once("dialog", lambda dialog: dialog.dismiss())
        rows.first.get_by_text("Delete", exact=True).click()
        expect(rows).to_have_count(2)
        page.once("dialog", lambda dialog: dialog.accept())
        rows.first.get_by_text("Delete", exact=True).click()
        expect(rows).to_have_count(1)
        page.once("dialog", lambda dialog: dialog.accept("wrong"))
        page.get_by_text("Delete all records").click()
        expect(rows).to_have_count(1)
        page.once("dialog", lambda dialog: dialog.accept("DELETE ALL"))
        page.get_by_text("Delete all records").click()
        expect(page.get_by_text("No saved assessments")).to_be_visible()
        page.reload()
        expect(page.get_by_text("No saved assessments")).to_be_visible()
        browser.close()
        print("Disposable mobile history checks passed")


def main(workflow=check):
    with TemporaryDirectory() as folder:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "ovanet.api:app", "--host", "127.0.0.1",
             "--port", str(port), "--no-access-log", "--log-level", "warning"], cwd=ROOT,
            env=dict(os.environ, OVANET_HISTORY_DB=str(Path(folder) / "isolated.sqlite3")))
        try:
            for _ in range(60):
                if server.poll() is not None:
                    raise RuntimeError("Server failed")
                try:
                    with urlopen(url, timeout=1) as response:
                        assert response.status == 200
                    break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError("Build the frontend before running this test")
            workflow(url)
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
    main(check_private_controls)
