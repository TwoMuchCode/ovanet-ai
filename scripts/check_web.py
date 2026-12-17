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

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".venv/browser-test"))
from playwright.sync_api import expect, sync_playwright


def scan(seed):
    b = BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 256, (320, 450), dtype=np.uint8)
    Image.fromarray(pixels).save(b, format="PNG")
    return {"name": "fixture.png", "mimeType": "image/png", "buffer": b.getvalue()}


def check(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", args=["--disable-webgl"])
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda msg: print(msg.text[:120]) if msg.type == "error" else None)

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
        expect(button("Pause animation")).to_be_visible()
        expect(page.locator("output")).to_have_text("Acoustic sweep", timeout=8000)
        snap("sweep")
        expect(page.locator("output")).to_have_text("Candidate detection")
        expect(page.locator("output")).to_have_text("Spatial graph")
        snap("graph")
        expect(page.locator("output")).to_have_text("Three layers", timeout=8500)
        button("Pause animation").click()
        snap("planes")
        page.emulate_media(reduced_motion="reduce")
        page.reload()
        expect(button("Resume animation")).to_be_visible()
        for w, h in [(1920, 1080), (820, 1024), (360, 780)]:
            page.set_viewport_size({"width": w, "height": h})
            fits()
        snap("phone")
        button("Menu").click()
        page.get_by_role("link", name="Analyze", exact=True).click()
        fits()
        page.set_viewport_size({"width": 1366, "height": 768})
        snap("upload")
        upload = page.locator('input[type="file"]').first
        upload.set_input_files(dict(scan(0), buffer=b"invalid"))
        button("Analyze scan").click()
        expect(page.get_by_role("alert")).to_be_visible()
        for i in (1, 2):
            upload.set_input_files(scan(i))
            button("Analyze scan").click()
            expect(page.get_by_text("Scan review", exact=True)).to_be_visible(timeout=20000)
            button("Graph").click()
            button("Zoom in").click()
            button("Fit").click()
            page.get_by_text("Explain the score", exact=True).click()
            page.evaluate("window.scrollTo(0,0)")
            snap("viewer")
            page.get_by_text("Clinical checklist", exact=True).click()
            page.get_by_label("Age in completed years").fill("32")
            page.get_by_label("Years since first period").fill("19")
            page.get_by_label("In reproductive years").select_option("true")
            page.get_by_label("Professional ultrasound report").select_option("false")
            button("Evaluate checklist").click()
            page.get_by_label("Include reviewed checklist").check()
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
        rows.first.get_by_text("Details").click()
        expect(page.get_by_text("Saved clinical checklist")).to_be_visible()
        button("Back to history").click()
        for i in (0, 1):
            rows.nth(i).get_by_role("checkbox").check()
        button("Compare (2/2)").click()
        expect(page.get_by_text("Image unavailable")).to_be_visible()
        download("Comparison PDF")
        snap("comparison")
        page.set_viewport_size({"width": 360, "height": 780})
        fits()
        assert not errors, errors
        browser.close()
        print("Edge workflow passed")


def main():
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
            check(url)
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
