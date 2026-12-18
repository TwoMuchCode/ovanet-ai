"""Capture the actual application using only synthetic fixtures on a disposable server."""
from scripts.check_web import main, scan, sync_playwright, cv2, np, expect
from .film_voice import WORK


def capture(url):
    WORK.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1440, "height": 960},
                                device_scale_factor=1.5, reduced_motion="reduce")
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url) else r.abort())
        page.goto(url + "#analyze")
        page.evaluate("document.fonts.ready")

        def snap(name, node=page):
            page.wait_for_timeout(300)
            node.screenshot(path=WORK / (name + ".jpg"), quality=98)

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        upload = page.locator('input[type="file"]').first
        gradient = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        upload.set_input_files(dict(scan(2), buffer=cv2.imencode(".png", gradient)[1].tobytes()))
        click("Analyze scan")
        expect(page.get_by_role("alert")).to_contain_text("sharp detail")
        snap("gate")
        upload.set_input_files(scan(1))
        snap("upload")
        click("Analyze scan")
        expect(page.get_by_text("Scan review", exact=True)).to_be_visible(timeout=20000)
        expect(page.locator(".summary")).to_contain_text("42.07")
        for layer in ("Original", "Region", "Candidates", "Graph", "Scoring"):
            click(layer)
            snap(layer.lower(), page.locator(".viewport"))
        snap("app")
        snap("score", page.locator(".summary"))
        page.get_by_text("Explain the score", exact=True).click()
        snap("terms", page.locator(".summary table"))
        click("Compare")
        upload.set_input_files(scan(5))
        click("Analyze scan")
        expect(page.get_by_text("Compare assessments", exact=True)).to_be_visible(timeout=20000)
        page.get_by_label("Comparison view").select_option("scoring")
        snap("pair", page.locator(".comparison"))
        browser.close()


if __name__ == "__main__":
    main(capture)
